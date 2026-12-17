"""Phase 2 baseline supervised model training, calibration audit, and evaluation."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from features import build_feature_extractor


RANDOM_STATE = 42
CONFIDENCE_THRESHOLDS = (0.50, 0.60, 0.70, 0.80, 0.90)


@dataclass(frozen=True)
class SplitMetrics:
    """Standard classification metrics on a single evaluation split."""

    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float


@dataclass(frozen=True)
class CalibrationMetrics:
    """Probability calibration metrics (multiclass Brier & 10-bin ECE)."""

    brier_score: float
    ece_10_bins: float


@dataclass(frozen=True)
class ThresholdPoint:
    """Coverage and accuracy at a given confidence threshold."""

    threshold: float
    count: int
    coverage_pct: float
    accuracy_pct: Optional[float]


def _compute_split_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> SplitMetrics:
    """Compute accuracy, macro P/R/F1, and weighted F1."""
    acc = float(accuracy_score(y_true, y_pred))
    mp, mr, mf1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    _, _, wf1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return SplitMetrics(
        accuracy=round(acc, 4),
        macro_precision=round(float(mp), 4),
        macro_recall=round(float(mr), 4),
        macro_f1=round(float(mf1), 4),
        weighted_f1=round(float(wf1), 4),
    )


def _compute_calibration_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: np.ndarray,
    n_bins: int = 10,
) -> CalibrationMetrics:
    """Compute multiclass Brier score and 10-bin Expected Calibration Error."""
    class_to_idx = {label: idx for idx, label in enumerate(classes)}
    y_indices = np.array([class_to_idx[label] for label in y_true], dtype=int)
    one_hot = np.zeros_like(probs, dtype=float)
    one_hot[np.arange(len(y_true)), y_indices] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    pred_indices = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)
    correctness = (pred_indices == y_indices).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_samples = len(y_true)
    for idx in range(n_bins):
        low, high = bin_edges[idx], bin_edges[idx + 1]
        if idx == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        if np.any(mask):
            bin_acc = float(np.mean(correctness[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (float(np.sum(mask)) / n_samples) * abs(bin_acc - bin_conf)

    return CalibrationMetrics(
        brier_score=round(brier, 4),
        ece_10_bins=round(ece, 4),
    )


def _compute_threshold_diagnostics(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: np.ndarray,
) -> list[ThresholdPoint]:
    """Compute coverage % and accuracy % across confidence thresholds."""
    pred_labels = classes[np.argmax(probs, axis=1)]
    max_probs = np.max(probs, axis=1)
    total = len(y_true)
    points: list[ThresholdPoint] = []
    for threshold in CONFIDENCE_THRESHOLDS:
        mask = max_probs >= threshold
        count = int(np.sum(mask))
        coverage_pct = round((count / total) * 100.0, 2) if total > 0 else 0.0
        acc_pct = (
            round(float(np.mean(pred_labels[mask] == y_true[mask])) * 100.0, 2)
            if count > 0
            else None
        )
        points.append(
            ThresholdPoint(
                threshold=threshold,
                count=count,
                coverage_pct=coverage_pct,
                accuracy_pct=acc_pct,
            )
        )
    return points


def _build_estimator(family: str, params: dict[str, Any]) -> Any:
    """Instantiate a classifier for one of the 3 baseline families."""
    if family == "MultinomialNB":
        return MultinomialNB(alpha=params["alpha"])
    if family == "LogisticRegression":
        return LogisticRegression(
            C=params["C"],
            class_weight=params["class_weight"],
            max_iter=2000,
            random_state=RANDOM_STATE,
        )
    if family == "LinearSVC":
        return LinearSVC(
            C=params["C"],
            class_weight=params["class_weight"],
            max_iter=3000,
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Unknown model family: {family}")


def _build_pipeline(family: str, feature_type: str, params: dict[str, Any]) -> Pipeline:
    """Build a fresh TF-IDF + classifier Pipeline."""
    return Pipeline(
        [
            ("features", build_feature_extractor(feature_type)),
            ("clf", _build_estimator(family, params)),
        ]
    )


def _measure_inference_ms(model: Any, texts: pd.Series) -> float:
    """Measure inference latency in milliseconds on the provided series."""
    start = time.perf_counter()
    _ = model.predict(texts)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return round(elapsed_ms, 2)


def _compute_grouped_cv_macro_f1(
    family: str,
    feature_type: str,
    params: dict[str, Any],
    X_train: pd.Series,
    y_train: pd.Series,
) -> tuple[float, float, int]:
    """Compute grouped CV Macro F1 on train.csv grouped by cleaned_text."""
    min_group_count = int(y_train.groupby(y_train).apply(lambda s: X_train.loc[s.index].nunique()).min())
    n_splits = min(5, max(2, min_group_count))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scores: list[float] = []
    for tr_idx, va_idx in cv.split(X_train, y_train, groups=X_train):
        pipe = _build_pipeline(family, feature_type, params)
        pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        preds = pipe.predict(X_train.iloc[va_idx])
        _, _, mf1, _ = precision_recall_fscore_support(
            y_train.iloc[va_idx], preds, average="macro", zero_division=0
        )
        scores.append(float(mf1))
    return round(float(np.mean(scores)), 4), round(float(np.std(scores)), 4), n_splits


def _candidate_grid() -> dict[str, list[dict[str, Any]]]:
    """Hyperparameter search spaces per model family."""
    return {
        "MultinomialNB": [{"alpha": a} for a in (0.1, 0.5, 1.0)],
        "LogisticRegression": [
            {"C": c, "class_weight": cw}
            for c in (0.5, 1.0, 2.0, 5.0)
            for cw in (None, "balanced")
        ],
        "LinearSVC": [
            {"C": c, "class_weight": cw}
            for c in (0.25, 0.5, 1.0, 2.0)
            for cw in (None, "balanced")
        ],
    }


def _top_confused_pairs(
    cm: np.ndarray,
    labels: list[str],
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Extract top-k off-diagonal confusion pairs."""
    pairs: list[dict[str, Any]] = []
    for i, true_label in enumerate(labels):
        for j, pred_label in enumerate(labels):
            if i != j and cm[i, j] > 0:
                pairs.append(
                    {
                        "true_category": true_label,
                        "predicted_category": pred_label,
                        "count": int(cm[i, j]),
                    }
                )
    pairs.sort(key=lambda item: item["count"], reverse=True)
    return pairs[:top_k]


def run_training(
    data_dir: Path,
    models_dir: Path,
    reports_dir: Path,
) -> dict[str, Any]:
    """Execute Phase 2 baseline comparison, calibration audit, and artifact export."""
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    X_train, y_train = train_df["cleaned_text"].astype(str), train_df["normalized_category"].astype(str)
    X_val, y_val = val_df["cleaned_text"].astype(str), val_df["normalized_category"].astype(str)
    X_test, y_test = test_df["cleaned_text"].astype(str), test_df["normalized_category"].astype(str)

    grid = _candidate_grid()
    feature_comparison: list[dict[str, Any]] = []
    finalists: dict[str, dict[str, Any]] = {}
    fitted_finalists: dict[str, Pipeline] = {}

    # 1. Tune on val.csv only (never touch test.csv during selection)
    for family, param_list in grid.items():
        best_overall: Optional[dict[str, Any]] = None
        best_pipe: Optional[Pipeline] = None

        for feature_type in ("word", "word_char"):
            best_for_feature: Optional[dict[str, Any]] = None
            for params in param_list:
                pipe = _build_pipeline(family, feature_type, params)
                t0 = time.perf_counter()
                pipe.fit(X_train, y_train)
                train_time_s = round(time.perf_counter() - t0, 3)

                val_preds = pipe.predict(X_val)
                val_metrics = _compute_split_metrics(y_val.to_numpy(), val_preds)

                record = {
                    "family": family,
                    "feature_type": feature_type,
                    "params": params,
                    "train_time_s": train_time_s,
                    "val_metrics": asdict(val_metrics),
                }
                if (
                    best_for_feature is None
                    or val_metrics.macro_f1 > best_for_feature["val_metrics"]["macro_f1"]
                ):
                    best_for_feature = record
                if (
                    best_overall is None
                    or val_metrics.macro_f1 > best_overall["val_metrics"]["macro_f1"]
                ):
                    best_overall = record
                    best_pipe = pipe

            assert best_for_feature is not None
            feature_comparison.append(best_for_feature)

        assert best_overall is not None and best_pipe is not None
        cv_mean, cv_std, cv_splits = _compute_grouped_cv_macro_f1(
            family,
            best_overall["feature_type"],
            best_overall["params"],
            X_train,
            y_train,
        )
        # Single test evaluation for this finalist
        test_preds = best_pipe.predict(X_test)
        test_metrics = _compute_split_metrics(y_test.to_numpy(), test_preds)
        latency_ms = _measure_inference_ms(best_pipe, X_test)

        # Temporary serialization to measure size KB
        tmp_path = models_dir / f"_tmp_{family}.joblib"
        models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_pipe, tmp_path)
        size_kb = round(tmp_path.stat().st_size / 1024.0, 2)
        tmp_path.unlink(missing_ok=True)

        best_overall["grouped_cv"] = {
            "n_splits": cv_splits,
            "macro_f1_mean": cv_mean,
            "macro_f1_std": cv_std,
        }
        best_overall["test_metrics"] = asdict(test_metrics)
        best_overall["inference_latency_ms_320_rows"] = latency_ms
        best_overall["model_size_kb"] = size_kb

        finalists[family] = best_overall
        fitted_finalists[family] = best_pipe

    # 2. Probability calibration audit (LogReg + Calibrated LinearSVC)
    min_class_count = int(y_train.value_counts().min())
    cal_cv = min(3, max(2, min_class_count))
    svm_cfg = finalists["LinearSVC"]
    svm_base = _build_pipeline("LinearSVC", svm_cfg["feature_type"], svm_cfg["params"])
    calibrated_svm = CalibratedClassifierCV(
        estimator=svm_base,
        method="sigmoid",
        cv=cal_cv,
    )
    t0 = time.perf_counter()
    calibrated_svm.fit(X_train, y_train)
    cal_train_time_s = round(time.perf_counter() - t0, 3)

    cal_val_preds = calibrated_svm.predict(X_val)
    cal_test_preds = calibrated_svm.predict(X_test)
    cal_val_metrics = _compute_split_metrics(y_val.to_numpy(), cal_val_preds)
    cal_test_metrics = _compute_split_metrics(y_test.to_numpy(), cal_test_preds)

    logreg_pipe = fitted_finalists["LogisticRegression"]
    calibration_audit: dict[str, Any] = {}
    for name, model in (
        ("LogisticRegression", logreg_pipe),
        ("CalibratedLinearSVC", calibrated_svm),
    ):
        val_probs = model.predict_proba(X_val)
        test_probs = model.predict_proba(X_test)
        classes = model.classes_
        calibration_audit[name] = {
            "val_calibration": asdict(
                _compute_calibration_metrics(y_val.to_numpy(), val_probs, classes)
            ),
            "test_calibration": asdict(
                _compute_calibration_metrics(y_test.to_numpy(), test_probs, classes)
            ),
            "val_thresholds": [
                asdict(p)
                for p in _compute_threshold_diagnostics(y_val.to_numpy(), val_probs, classes)
            ],
            "test_thresholds": [
                asdict(p)
                for p in _compute_threshold_diagnostics(y_test.to_numpy(), test_probs, classes)
            ],
        }

    finalists["LinearSVC"]["calibrated"] = {
        "cv_folds": cal_cv,
        "train_time_s": cal_train_time_s,
        "val_metrics": asdict(cal_val_metrics),
        "test_metrics": asdict(cal_test_metrics),
        "inference_latency_ms_320_rows": _measure_inference_ms(calibrated_svm, X_test),
    }

    # 3. Select winner strictly by val.csv Macro F1
    winner_family = max(
        finalists.keys(),
        key=lambda fam: finalists[fam]["val_metrics"]["macro_f1"],
    )
    winner_model: Any = (
        calibrated_svm if winner_family == "LinearSVC" else fitted_finalists[winner_family]
    )
    winner_eval_model = fitted_finalists[winner_family]

    model_path = models_dir / "baseline_supervised.joblib"
    joblib.dump(winner_model, model_path)
    winner_size_kb = round(model_path.stat().st_size / 1024.0, 2)

    # 4. Per-category test metrics and confusion matrix for winning model
    winner_test_preds = winner_model.predict(X_test)
    labels = sorted(y_train.unique().tolist())
    cm = confusion_matrix(y_test, winner_test_preds, labels=labels)

    reports_dir.mkdir(parents=True, exist_ok=True)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    cm_df.to_csv(reports_dir / "phase2_confusion_matrix.csv", index_label="true_category")

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_test, winner_test_preds, labels=labels, zero_division=0
    )
    per_cat_df = pd.DataFrame(
        {
            "category": labels,
            "precision": np.round(prec, 4),
            "recall": np.round(rec, 4),
            "f1": np.round(f1, 4),
            "support": sup.astype(int),
            "is_rare_test_support_le_5": sup <= 5,
        }
    ).sort_values(["f1", "support"], ascending=[True, True])
    per_cat_df.to_csv(reports_dir / "phase2_per_category_test.csv", index=False)

    top_confusions = _top_confused_pairs(cm, labels, top_k=10)

    metrics_payload = {
        "winner_family": winner_family,
        "winner_saved_calibrated": winner_family == "LinearSVC",
        "winner_model_path": str(model_path),
        "winner_model_size_kb": winner_size_kb,
        "selection_criterion": "val.csv Macro F1",
        "finalists": finalists,
        "feature_comparison": feature_comparison,
        "calibration_audit": calibration_audit,
        "top_10_confused_pairs_test": top_confusions,
    }
    (reports_dir / "phase2_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    metadata_payload = {
        "winner_family": winner_family,
        "feature_type": finalists[winner_family]["feature_type"],
        "params": finalists[winner_family]["params"],
        "is_calibrated_wrapper": winner_family == "LinearSVC",
        "classes": labels,
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "val_macro_f1": finalists[winner_family]["val_metrics"]["macro_f1"],
        "test_macro_f1": finalists[winner_family]["test_metrics"]["macro_f1"],
        "model_size_kb": winner_size_kb,
    }
    (models_dir / "baseline_metadata.json").write_text(
        json.dumps(metadata_payload, indent=2), encoding="utf-8"
    )

    report_md = _build_baseline_report(
        metrics_payload=metrics_payload,
        per_cat_df=per_cat_df,
        winner_eval_test_metrics=(
            finalists[winner_family]["calibrated"]["test_metrics"]
            if winner_family == "LinearSVC"
            else finalists[winner_family]["test_metrics"]
        ),
    )
    (reports_dir / "phase2_baseline_report.md").write_text(report_md, encoding="utf-8")
    return metrics_payload


def _build_baseline_report(
    metrics_payload: dict[str, Any],
    per_cat_df: pd.DataFrame,
    winner_eval_test_metrics: dict[str, Any],
) -> str:
    """Format the Phase 2 baseline comparison and calibration markdown report."""
    finalists = metrics_payload["finalists"]
    winner = metrics_payload["winner_family"]

    lines: list[str] = [
        "# Phase 2 Baseline Model Development Report",
        "",
        f"- **Winning Model Family (selected on `val.csv` Macro F1):** `{winner}`"
        + (" (saved with `CalibratedClassifierCV` sigmoid wrapper)" if metrics_payload["winner_saved_calibrated"] else ""),
        f"- **Saved Model Artifact:** `{metrics_payload['winner_model_path']}` ({metrics_payload['winner_model_size_kb']:.2f} KB)",
        f"- **Winning Model Test Macro F1 (saved artifact):** {winner_eval_test_metrics['macro_f1']:.4f} (Accuracy: {winner_eval_test_metrics['accuracy']:.4f})",
        "",
        "## Model Family Comparison (Validation & Test)",
        "",
        "| Model Family | Features | Val Acc | Val Macro F1 | Test Acc | Test Macro P | Test Macro R | Test Macro F1 | Test Weighted F1 | Train CV Macro F1 | Latency (320 rows, ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for fam in ("MultinomialNB", "LogisticRegression", "LinearSVC"):
        info = finalists[fam]
        vm = info["val_metrics"]
        tm = info["test_metrics"]
        cv = info["grouped_cv"]
        lines.append(
            f"| `{fam}` | `{info['feature_type']}` | {vm['accuracy']:.4f} | {vm['macro_f1']:.4f} | "
            f"{tm['accuracy']:.4f} | {tm['macro_precision']:.4f} | {tm['macro_recall']:.4f} | "
            f"{tm['macro_f1']:.4f} | {tm['weighted_f1']:.4f} | "
            f"{cv['macro_f1_mean']:.4f} ± {cv['macro_f1_std']:.4f} | {info['inference_latency_ms_320_rows']:.2f} |"
        )

    if "calibrated" in finalists["LinearSVC"]:
        cal = finalists["LinearSVC"]["calibrated"]
        cvm = cal["val_metrics"]
        ctm = cal["test_metrics"]
        lines.append(
            f"| `CalibratedLinearSVC` | `{finalists['LinearSVC']['feature_type']}` | {cvm['accuracy']:.4f} | {cvm['macro_f1']:.4f} | "
            f"{ctm['accuracy']:.4f} | {ctm['macro_precision']:.4f} | {ctm['macro_recall']:.4f} | "
            f"{ctm['macro_f1']:.4f} | {ctm['weighted_f1']:.4f} | N/A | {cal['inference_latency_ms_320_rows']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Feature Representation Comparison (`word` vs `word_char`)",
            "",
            "| Model Family | Feature Set | Val Accuracy | Val Macro F1 |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    for row in metrics_payload["feature_comparison"]:
        lines.append(
            f"| `{row['family']}` | `{row['feature_type']}` | "
            f"{row['val_metrics']['accuracy']:.4f} | {row['val_metrics']['macro_f1']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Per-Category Test Performance (Winning Model)",
            "",
            "| Category | Support | Precision | Recall | F1 | Flag |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for _, r in per_cat_df.iterrows():
        flag = "Low Support (<=5)" if bool(r["is_rare_test_support_le_5"]) else ""
        lines.append(
            f"| `{r['category']}` | {int(r['support'])} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {flag} |"
        )

    lines.extend(
        [
            "",
            "## Top 10 Confused Category Pairs (Test Set)",
            "",
            "| True Category | Predicted Category | Count |",
            "| --- | --- | ---: |",
        ]
    )
    for pair in metrics_payload["top_10_confused_pairs_test"]:
        lines.append(
            f"| `{pair['true_category']}` | `{pair['predicted_category']}` | {pair['count']} |"
        )

    lines.extend(["", "## Probability Calibration & Confidence-Threshold Diagnostics", ""])
    for cal_name, cal_data in metrics_payload["calibration_audit"].items():
        vc = cal_data["val_calibration"]
        tc = cal_data["test_calibration"]
        lines.extend(
            [
                f"### `{cal_name}`",
                f"- **Validation Brier / ECE (10 bins):** {vc['brier_score']:.4f} / {vc['ece_10_bins']:.4f}",
                f"- **Test Brier / ECE (10 bins):** {tc['brier_score']:.4f} / {tc['ece_10_bins']:.4f}",
                "",
                "| Threshold | Val Count | Val Coverage % | Val Accuracy % | Test Count | Test Coverage % | Test Accuracy % |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for vp, tp in zip(cal_data["val_thresholds"], cal_data["test_thresholds"]):
            va = f"{vp['accuracy_pct']:.2f}%" if vp["accuracy_pct"] is not None else "N/A"
            ta = f"{tp['accuracy_pct']:.2f}%" if tp["accuracy_pct"] is not None else "N/A"
            lines.append(
                f"| >= {vp['threshold']:.2f} | {vp['count']} | {vp['coverage_pct']:.2f}% | {va} | "
                f"{tp['count']} | {tp['coverage_pct']:.2f}% | {ta} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Selection Rationale & Honest Limitations",
            f"- `{winner}` achieved the highest `val.csv` Macro F1 among the 3 linear/probabilistic families and maintains sub-second batch inference latency.",
            "- Combining word (1,2)-grams with character `char_wb` (3,5)-grams helps capture Hinglish spelling variants and domain abbreviations.",
            "- **Limitations:** Macro F1 is sensitive to low-support core categories (`support <= 5` in `test.csv`) and overlapping/ambiguous complaint subtypes (e.g., positive balance disconnected vs. power in meter but site disconnected) as well as the 30 conflicting normalized texts identified in Phase 1.",
            "- Calibration diagnostics provide empirical confidence-coverage trade-offs for Phase 3 pseudo-labeling thresholds and Phase 4 novelty/unknown routing.",
            "",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for Phase 2 baseline training."""
    parser = argparse.ArgumentParser(description="Train and audit Phase 2 baseline models.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    payload = run_training(
        data_dir=args.data_dir,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
    )
    winner = payload["winner_family"]
    print(
        f"Phase 2 complete: winner={winner}, "
        f"val_macro_f1={payload['finalists'][winner]['val_metrics']['macro_f1']:.4f}, "
        f"test_macro_f1={payload['finalists'][winner]['test_metrics']['macro_f1']:.4f}, "
        f"model_size_kb={payload['winner_model_size_kb']:.2f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
