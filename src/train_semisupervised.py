"""Phase 3 guarded semi-supervised self-training experiment and final export."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from features import build_feature_extractor
from text_utils import normalize_complaint_text, word_count


RANDOM_STATE = 42
TAU_GRID = (0.65, 0.70, 0.75, 0.80)
MARGIN_DELTA = 0.20
MAX_ITERATIONS = 2
RARE_F1_DROP_TOLERANCE = 0.02
SHORT_TEXT_WORD_THRESHOLD = 3


@dataclass(frozen=True)
class EvalSummary:
    """Classification metrics including rare-class Macro F1."""

    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    rare_macro_f1: float


def _evaluate_model(
    model: Any,
    X: pd.Series,
    y: pd.Series,
    labels: list[str],
    rare_categories: set[str],
) -> EvalSummary:
    """Compute overall and rare-class metrics without mutating state."""
    y_true = y.to_numpy()
    y_pred = model.predict(X)
    acc = float(accuracy_score(y_true, y_pred))
    mp, mr, mf1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    _, _, wf1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    _, _, per_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    rare_indices = [i for i, lbl in enumerate(labels) if lbl in rare_categories]
    rare_mf1 = float(np.mean(per_f1[rare_indices])) if rare_indices else 0.0

    return EvalSummary(
        accuracy=round(acc, 4),
        macro_precision=round(float(mp), 4),
        macro_recall=round(float(mr), 4),
        macro_f1=round(float(mf1), 4),
        weighted_f1=round(float(wf1), 4),
        rare_macro_f1=round(rare_mf1, 4),
    )


def _fit_calibrated_svc(
    X_train: pd.Series,
    y_train: pd.Series,
    feature_type: str,
    svc_params: dict[str, Any],
) -> CalibratedClassifierCV:
    """Fit a fresh TF-IDF + LinearSVC + CalibratedClassifierCV pipeline from scratch."""
    min_class_count = int(y_train.value_counts().min())
    cal_cv = min(3, max(2, min_class_count))
    base_pipe = Pipeline(
        [
            ("features", build_feature_extractor(feature_type)),
            (
                "clf",
                LinearSVC(
                    C=svc_params["C"],
                    class_weight=svc_params["class_weight"],
                    max_iter=3000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    calibrated = CalibratedClassifierCV(
        estimator=base_pipe,
        method="sigmoid",
        cv=cal_cv,
    )
    calibrated.fit(X_train, y_train)
    return calibrated


def _select_confident_pseudo_labels(
    probs: np.ndarray,
    classes: np.ndarray,
    tau: float,
    margin_delta: float,
    cap_mode: str,
    remaining_caps: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select indices, predicted labels, and confidence scores passing guards."""
    sorted_probs = np.sort(probs, axis=1)
    top1_prob = sorted_probs[:, -1]
    top2_prob = sorted_probs[:, -2] if probs.shape[1] >= 2 else np.zeros_like(top1_prob)
    margins = top1_prob - top2_prob
    pred_idx = np.argmax(probs, axis=1)
    pred_labels = classes[pred_idx]

    qualifying_mask = (top1_prob >= tau) & (margins >= margin_delta)
    qualifying_indices = np.where(qualifying_mask)[0]
    if len(qualifying_indices) == 0:
        return np.array([], dtype=int), np.array([], dtype=object), np.array([], dtype=float)

    if cap_mode == "uncapped":
        return (
            qualifying_indices,
            pred_labels[qualifying_indices],
            top1_prob[qualifying_indices],
        )

    # Capped mode: rank per class by top1_prob then margin descending
    selected: list[int] = []
    by_class: dict[str, list[tuple[float, float, int]]] = {}
    for idx in qualifying_indices:
        lbl = str(pred_labels[idx])
        by_class.setdefault(lbl, []).append((float(top1_prob[idx]), float(margins[idx]), int(idx)))

    for lbl, candidates in by_class.items():
        allowed = remaining_caps.get(lbl, 0)
        if allowed <= 0:
            continue
        candidates.sort(key=lambda item: (item[0], item[1], -item[2]), reverse=True)
        for _, _, idx in candidates[:allowed]:
            selected.append(idx)

    selected_arr = np.array(sorted(selected), dtype=int)
    if len(selected_arr) == 0:
        return selected_arr, np.array([], dtype=object), np.array([], dtype=float)
    return selected_arr, pred_labels[selected_arr], top1_prob[selected_arr]


def _run_self_training(
    X_seed: pd.Series,
    y_seed: pd.Series,
    X_unlabeled: pd.Series,
    eval_only_unlabeled_y: Optional[pd.Series],
    feature_type: str,
    svc_params: dict[str, Any],
    tau: float,
    cap_mode: str,
    max_iters: int = MAX_ITERATIONS,
) -> dict[str, Any]:
    """Run guarded iterative self-training refitting from scratch each round."""
    seed_counts = y_seed.value_counts().to_dict()
    remaining_caps = {str(k): int(v) * 2 for k, v in seed_counts.items()}

    cur_X = X_seed.reset_index(drop=True).copy()
    cur_y = y_seed.reset_index(drop=True).copy()

    pool_df = pd.DataFrame({"cleaned_text": X_unlabeled.reset_index(drop=True)})
    if eval_only_unlabeled_y is not None:
        pool_df["_eval_only_label"] = eval_only_unlabeled_y.reset_index(drop=True)

    accepted_pseudo_labels: list[str] = []
    accepted_eval_labels: list[str] = []
    iters_completed = 0

    model = _fit_calibrated_svc(cur_X, cur_y, feature_type, svc_params)

    for iteration in range(1, max_iters + 1):
        if pool_df.empty:
            break
        probs = model.predict_proba(pool_df["cleaned_text"])
        sel_idx, sel_labels, _ = _select_confident_pseudo_labels(
            probs=probs,
            classes=model.classes_,
            tau=tau,
            margin_delta=MARGIN_DELTA,
            cap_mode=cap_mode,
            remaining_caps=remaining_caps,
        )
        if len(sel_idx) == 0:
            break

        iters_completed = iteration
        sel_texts = pool_df.iloc[sel_idx]["cleaned_text"].reset_index(drop=True)
        sel_labels_series = pd.Series(sel_labels, dtype=object)

        accepted_pseudo_labels.extend(str(x) for x in sel_labels)
        if "_eval_only_label" in pool_df.columns:
            accepted_eval_labels.extend(
                str(x) for x in pool_df.iloc[sel_idx]["_eval_only_label"].tolist()
            )

        if cap_mode == "capped_2x":
            for lbl in sel_labels:
                lbl_str = str(lbl)
                remaining_caps[lbl_str] = max(0, remaining_caps.get(lbl_str, 0) - 1)

        cur_X = pd.concat([cur_X, sel_texts], ignore_index=True)
        cur_y = pd.concat([cur_y, sel_labels_series], ignore_index=True)
        pool_df = pool_df.drop(pool_df.index[sel_idx]).reset_index(drop=True)

        # Strictly refit TF-IDF + classifier from scratch on seed + accepted pseudo-labels
        model = _fit_calibrated_svc(cur_X, cur_y, feature_type, svc_params)

    accepted_count = len(accepted_pseudo_labels)
    total_pool = len(X_unlabeled)
    accepted_pct = round((accepted_count / total_pool) * 100.0, 2) if total_pool > 0 else 0.0

    purity_pct: Optional[float] = None
    if eval_only_unlabeled_y is not None and accepted_count > 0:
        matches = sum(
            1 for p, t in zip(accepted_pseudo_labels, accepted_eval_labels) if p == t
        )
        purity_pct = round((matches / accepted_count) * 100.0, 2)

    pseudo_dist = pd.Series(accepted_pseudo_labels, dtype=object).value_counts().to_dict()

    return {
        "model": model,
        "tau": tau,
        "cap_mode": cap_mode,
        "iterations_run": iters_completed,
        "accepted_count": accepted_count,
        "total_pool_count": total_pool,
        "accepted_pct": accepted_pct,
        "purity_pct": purity_pct,
        "pseudo_class_distribution": {str(k): int(v) for k, v in pseudo_dist.items()},
    }


def _load_extra_unlabeled_texts(extra_path: Path) -> pd.Series:
    """Load and normalize external unlabeled complaint texts (no raw text logged)."""
    if not extra_path.exists():
        raise FileNotFoundError(f"Extra unlabeled file not found: {extra_path}")

    suffix = extra_path.suffix.lower()
    if suffix in {".xlsx", ".xlsm", ".xls"}:
        engine = "openpyxl" if suffix in {".xlsx", ".xlsm"} else None
        with pd.ExcelFile(extra_path, engine=engine) as xf:
            sheet = (
                "Complaint Details Report"
                if "Complaint Details Report" in xf.sheet_names
                else xf.sheet_names[0]
            )
            df = pd.read_excel(xf, sheet_name=sheet)
    elif suffix == ".csv":
        df = pd.read_csv(extra_path)
    else:
        raise ValueError(f"Unsupported extra unlabeled format '{suffix}'.")

    text_col = None
    for candidate in ("cleaned_text", "COMPLAINT_DETAILS", "complaint_text", "text"):
        if candidate in df.columns:
            text_col = candidate
            break
    if text_col is None:
        raise ValueError(
            "Could not find text column ('cleaned_text' or 'COMPLAINT_DETAILS') in extra unlabeled file."
        )

    cleaned = df[text_col].apply(normalize_complaint_text)
    valid = cleaned[cleaned.apply(word_count) >= SHORT_TEXT_WORD_THRESHOLD].reset_index(drop=True)
    return valid


def run_semisupervised(
    data_dir: Path,
    models_dir: Path,
    reports_dir: Path,
    extra_unlabeled_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Execute Phase 3 controlled self-training experiment and retention export."""
    meta = json.loads((models_dir / "baseline_metadata.json").read_text(encoding="utf-8"))
    feature_type = str(meta["feature_type"])
    svc_params = dict(meta["params"])
    labels = list(meta["classes"])

    semi_labeled = pd.read_csv(data_dir / "train_semi_labeled.csv")
    semi_unlabeled = pd.read_csv(data_dir / "train_semi_unlabeled.csv")
    train_full = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    X_seed = semi_labeled["cleaned_text"].astype(str)
    y_seed = semi_labeled["normalized_category"].astype(str)
    X_unlab = semi_unlabeled["cleaned_text"].astype(str)
    # _eval_only_label is ONLY used post-selection for purity diagnostics
    eval_only_y = semi_unlabeled["_eval_only_label"].astype(str)

    X_val, y_val = val_df["cleaned_text"].astype(str), val_df["normalized_category"].astype(str)
    X_test, y_test = test_df["cleaned_text"].astype(str), test_df["normalized_category"].astype(str)

    # Identify rare categories strictly from validation/test support <= 5
    # (never using test_df during validation selection)
    val_counts = y_val.value_counts()
    val_rare_categories = set(val_counts[val_counts <= 5].index.astype(str))
    test_counts = y_test.value_counts()
    test_rare_categories = set(test_counts[test_counts <= 5].index.astype(str))

    # Step A: Supervised-50% baseline
    sup50_model = _fit_calibrated_svc(X_seed, y_seed, feature_type, svc_params)
    sup50_val = _evaluate_model(sup50_model, X_val, y_val, labels, val_rare_categories)
    sup50_test = _evaluate_model(sup50_model, X_test, y_test, labels, test_rare_categories)

    # Step B: Guarded Self-Training sweep on val.csv
    sweep_records: list[dict[str, Any]] = []
    best_candidate: Optional[dict[str, Any]] = None
    best_fallback: Optional[dict[str, Any]] = None

    for cap_mode in ("uncapped", "capped_2x"):
        for tau in TAU_GRID:
            res = _run_self_training(
                X_seed=X_seed,
                y_seed=y_seed,
                X_unlabeled=X_unlab,
                eval_only_unlabeled_y=eval_only_y,
                feature_type=feature_type,
                svc_params=svc_params,
                tau=tau,
                cap_mode=cap_mode,
            )
            val_eval = _evaluate_model(
                res["model"], X_val, y_val, labels, val_rare_categories
            )
            passes_rare_guard = (
                val_eval.rare_macro_f1 >= sup50_val.rare_macro_f1 - RARE_F1_DROP_TOLERANCE
            )
            record = {
                "tau": tau,
                "cap_mode": cap_mode,
                "iterations_run": res["iterations_run"],
                "accepted_count": res["accepted_count"],
                "total_pool_count": res["total_pool_count"],
                "accepted_pct": res["accepted_pct"],
                "purity_pct": res["purity_pct"],
                "val_metrics": asdict(val_eval),
                "passes_rare_guard": passes_rare_guard,
                "pseudo_class_distribution": res["pseudo_class_distribution"],
            }
            sweep_records.append(
                {k: v for k, v in record.items()}
            )
            candidate_obj = {"record": record, "model": res["model"]}

            if passes_rare_guard:
                if best_candidate is None or (
                    val_eval.macro_f1,
                    val_eval.rare_macro_f1,
                ) > (
                    best_candidate["record"]["val_metrics"]["macro_f1"],
                    best_candidate["record"]["val_metrics"]["rare_macro_f1"],
                ):
                    best_candidate = candidate_obj

            if best_fallback is None or (
                val_eval.macro_f1,
                val_eval.rare_macro_f1,
            ) > (
                best_fallback["record"]["val_metrics"]["macro_f1"],
                best_fallback["record"]["val_metrics"]["rare_macro_f1"],
            ):
                best_fallback = candidate_obj

    chosen = best_candidate if best_candidate is not None else best_fallback
    assert chosen is not None
    selected_rec = chosen["record"]
    self_trained_model = chosen["model"]

    # Step D: Single evaluation on test.csv for selected Self-Trained and Full-Supervised-100%
    self_test = _evaluate_model(
        self_trained_model, X_test, y_test, labels, test_rare_categories
    )

    full_model_path = models_dir / "baseline_supervised.joblib"
    full_model = joblib.load(full_model_path)
    full_val = _evaluate_model(full_model, X_val, y_val, labels, val_rare_categories)
    full_test = _evaluate_model(full_model, X_test, y_test, labels, test_rare_categories)

    # Controlled 50% improvement check
    delta_test_macro_f1 = round(self_test.macro_f1 - sup50_test.macro_f1, 4)
    delta_test_rare_f1 = round(self_test.rare_macro_f1 - sup50_test.rare_macro_f1, 4)
    self_improved_over_sup50 = delta_test_macro_f1 > 0 and delta_test_rare_f1 >= -RARE_F1_DROP_TOLERANCE

    # Optional external unlabeled pool run (starting from full 1,597-row train.csv)
    extra_run_summary: Optional[dict[str, Any]] = None
    retain_extra_model = False
    extra_model_obj = None

    if extra_unlabeled_path is not None:
        extra_texts = _load_extra_unlabeled_texts(extra_unlabeled_path)
        extra_res = _run_self_training(
            X_seed=train_full["cleaned_text"].astype(str),
            y_seed=train_full["normalized_category"].astype(str),
            X_unlabeled=extra_texts,
            eval_only_unlabeled_y=None,
            feature_type=feature_type,
            svc_params=svc_params,
            tau=float(selected_rec["tau"]),
            cap_mode=str(selected_rec["cap_mode"]),
        )
        extra_val = _evaluate_model(
            extra_res["model"], X_val, y_val, labels, val_rare_categories
        )
        extra_test = _evaluate_model(
            extra_res["model"], X_test, y_test, labels, test_rare_categories
        )
        beats_full = (
            extra_test.macro_f1 > full_test.macro_f1
            and extra_test.rare_macro_f1 >= full_test.rare_macro_f1 - RARE_F1_DROP_TOLERANCE
        )
        retain_extra_model = beats_full
        extra_model_obj = extra_res["model"]
        extra_run_summary = {
            "source_path": str(extra_unlabeled_path),
            "valid_unlabeled_rows": int(len(extra_texts)),
            "accepted_count": extra_res["accepted_count"],
            "accepted_pct": extra_res["accepted_pct"],
            "val_metrics": asdict(extra_val),
            "test_metrics": asdict(extra_test),
            "beats_full_supervised_100": beats_full,
        }

    # Retention Rule & Final Classifier Export (Section 5.3)
    final_model_path = models_dir / "final_classifier.joblib"
    if retain_extra_model and extra_model_obj is not None:
        joblib.dump(extra_model_obj, final_model_path)
        retained_name = "Extra-Unlabeled-Self-Trained"
        retained_rows = int(len(train_full)) + int(extra_run_summary["accepted_count"])  # type: ignore[index]
        retention_reason = (
            "--extra-unlabeled improved test Macro F1 over Full-Supervised-100% "
            "without violating the rare-category F1 safeguard."
        )
    else:
        shutil.copy2(full_model_path, final_model_path)
        retained_name = "Full-Supervised-100%"
        retained_rows = int(len(train_full))
        if extra_unlabeled_path is None:
            retention_reason = (
                "Retained Full-Supervised-100% (1,597 verified rows) per Section 5.3 safeguard: "
                "no external --extra-unlabeled data was supplied, and the controlled 50% self-training "
                "experiment does not exceed full verified supervision."
            )
        else:
            retention_reason = (
                "Retained Full-Supervised-100% (1,597 verified rows) per Section 5.3 safeguard: "
                "--extra-unlabeled did not improve test Macro F1 without hurting rare categories."
            )

    final_size_kb = round(final_model_path.stat().st_size / 1024.0, 2)
    final_meta = {
        "retained_model": retained_name,
        "retained_model_path": str(final_model_path),
        "model_size_kb": final_size_kb,
        "training_row_count": retained_rows,
        "feature_type": feature_type,
        "svc_params": svc_params,
        "is_calibrated_wrapper": True,
        "classes": labels,
        "retention_reason": retention_reason,
    }
    (models_dir / "final_classifier_metadata.json").write_text(
        json.dumps(final_meta, indent=2), encoding="utf-8"
    )

    # Pseudo-label distribution by seed rarity (rare core vs majority/non-rare)
    seed_counts = y_seed.value_counts().to_dict()
    pseudo_dist = selected_rec["pseudo_class_distribution"]
    class_dist_rows: list[dict[str, Any]] = []
    for cls in labels:
        seed_cnt = int(seed_counts.get(cls, 0))
        added_cnt = int(pseudo_dist.get(cls, 0))
        class_dist_rows.append(
            {
                "category": cls,
                "seed_50_count": seed_cnt,
                "pseudo_added_count": added_cnt,
                "is_rare_core": cls in test_rare_categories,
            }
        )
    class_dist_rows.sort(key=lambda r: r["pseudo_added_count"], reverse=True)

    metrics_payload = {
        "controlled_experiment": {
            "seed_rows": int(len(semi_labeled)),
            "unlabeled_pool_rows": int(len(semi_unlabeled)),
            "supervised_50": {
                "val": asdict(sup50_val),
                "test": asdict(sup50_test),
            },
            "self_trained_50_plus_pseudo": {
                "selected_config": {
                    "tau": selected_rec["tau"],
                    "cap_mode": selected_rec["cap_mode"],
                    "margin_delta": MARGIN_DELTA,
                    "iterations_run": selected_rec["iterations_run"],
                    "accepted_count": selected_rec["accepted_count"],
                    "accepted_pct": selected_rec["accepted_pct"],
                    "purity_pct": selected_rec["purity_pct"],
                    "passes_rare_guard": selected_rec["passes_rare_guard"],
                },
                "val": selected_rec["val_metrics"],
                "test": asdict(self_test),
            },
            "full_supervised_100": {
                "val": asdict(full_val),
                "test": asdict(full_test),
            },
            "controlled_comparison_deltas": {
                "test_macro_f1_vs_sup50": delta_test_macro_f1,
                "test_rare_macro_f1_vs_sup50": delta_test_rare_f1,
                "self_training_improved_over_sup50": self_improved_over_sup50,
            },
        },
        "threshold_sweep": [
            {k: v for k, v in rec.items() if k != "pseudo_class_distribution"}
            for rec in sweep_records
        ],
        "selected_pseudo_class_distribution": class_dist_rows,
        "extra_unlabeled_run": extra_run_summary,
        "retention_decision": final_meta,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "phase3_semisupervised_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    report_md = _build_report_markdown(metrics_payload)
    (reports_dir / "phase3_semisupervised_report.md").write_text(
        report_md, encoding="utf-8"
    )
    return metrics_payload


def _build_report_markdown(payload: dict[str, Any]) -> str:
    """Format aggregated Phase 3 semi-supervised report (zero PII/raw text)."""
    ce = payload["controlled_experiment"]
    sup50 = ce["supervised_50"]
    st = ce["self_trained_50_plus_pseudo"]
    full = ce["full_supervised_100"]
    sel = st["selected_config"]
    deltas = ce["controlled_comparison_deltas"]
    ret = payload["retention_decision"]

    lines: list[str] = [
        "# Phase 3 Semi-Supervised Learning Experiment Report",
        "",
        "## Controlled Experiment Comparison (`train_semi_labeled.csv` + `train_semi_unlabeled.csv`)",
        f"- **Seed Set:** {ce['seed_rows']} labeled rows | **Unlabeled Pool:** {ce['unlabeled_pool_rows']} rows",
        (
            f"- **Selected Self-Training Config:** `tau >= {sel['tau']:.2f}`, `margin >= {MARGIN_DELTA:.2f}`, "
            f"`cap_mode = {sel['cap_mode']}`, iterations = {sel['iterations_run']}, "
            f"accepted = {sel['accepted_count']} ({sel['accepted_pct']:.2f}% of pool), "
            f"pseudo-label purity = {sel['purity_pct']:.2f}%"
        ),
        "",
        "| Model | Split | Accuracy | Macro P | Macro R | Macro F1 | Weighted F1 | Rare-Class Macro F1 (<=5) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for label, block in (
        ("Supervised-50% (799 rows)", sup50),
        (f"Self-Trained-50%+Pseudo ({799 + sel['accepted_count']} rows)", st),
        ("Full-Supervised-100% (1,597 rows)", full),
    ):
        for split_name, key in (("Val", "val"), ("Test", "test")):
            m = block[key]
            lines.append(
                f"| `{label}` | {split_name} | {m['accuracy']:.4f} | {m['macro_precision']:.4f} | "
                f"{m['macro_recall']:.4f} | {m['macro_f1']:.4f} | {m['weighted_f1']:.4f} | {m['rare_macro_f1']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## Confidence Threshold & Class-Cap Sweep (`val.csv` Selection)",
            "",
            "| Cap Mode | Tau | Iters | Accepted | Pool % | Purity % | Val Acc | Val Macro F1 | Val Rare F1 | Rare Guard |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in payload["threshold_sweep"]:
        vm = row["val_metrics"]
        purity = f"{row['purity_pct']:.2f}%" if row["purity_pct"] is not None else "N/A"
        guard = "PASS" if row["passes_rare_guard"] else "FAIL"
        lines.append(
            f"| `{row['cap_mode']}` | {row['tau']:.2f} | {row['iterations_run']} | "
            f"{row['accepted_count']} | {row['accepted_pct']:.2f}% | {purity} | "
            f"{vm['accuracy']:.4f} | {vm['macro_f1']:.4f} | {vm['rare_macro_f1']:.4f} | {guard} |"
        )

    dist_rows = payload["selected_pseudo_class_distribution"]
    rare_added = sum(r["pseudo_added_count"] for r in dist_rows if r["is_rare_core"])
    non_rare_added = sum(r["pseudo_added_count"] for r in dist_rows if not r["is_rare_core"])

    lines.extend(
        [
            "",
            "## Pseudo-Label Class Distribution Check (Selected Config)",
            f"- **Added to Non-Rare Core Categories:** {non_rare_added} | **Added to Rare Core Categories (test support <= 5):** {rare_added}",
            "",
            "| Category | Seed (50%) Count | Pseudo-Labels Added | Group |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for r in dist_rows:
        grp = "Rare Core (<=5)" if r["is_rare_core"] else "Non-Rare Core"
        lines.append(
            f"| `{r['category']}` | {r['seed_50_count']} | {r['pseudo_added_count']} | {grp} |"
        )

    if payload["extra_unlabeled_run"] is not None:
        ex = payload["extra_unlabeled_run"]
        lines.extend(
            [
                "",
                "## External `--extra-unlabeled` Run",
                f"- **Source:** `{ex['source_path']}` ({ex['valid_unlabeled_rows']} valid rows)",
                f"- **Accepted Pseudo-Labels:** {ex['accepted_count']} ({ex['accepted_pct']:.2f}%)",
                f"- **Test Macro F1:** {ex['test_metrics']['macro_f1']:.4f} (Rare F1: {ex['test_metrics']['rare_macro_f1']:.4f}) | Beats Full-Supervised-100%: {ex['beats_full_supervised_100']}",
            ]
        )

    lines.extend(
        [
            "",
            "## Retention Decision & Section 5.3 Safeguard Verdict",
            (
                f"- **Controlled 50% Experiment Result:** Self-Training changed `test.csv` Macro F1 by "
                f"`{deltas['test_macro_f1_vs_sup50']:+.4f}` and Rare-Class Macro F1 by "
                f"`{deltas['test_rare_macro_f1_vs_sup50']:+.4f}` vs `Supervised-50%` "
                f"(improved_with_rare_safeguard = `{deltas['self_training_improved_over_sup50']}`)."
            ),
            f"- **Retained Production Model (`models/final_classifier.joblib`):** `{ret['retained_model']}` ({ret['training_row_count']} training rows, {ret['model_size_kb']:.2f} KB)",
            f"- **Safeguard Verdict:** {ret['retention_reason']}",
            "",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for Phase 3 semi-supervised experiment."""
    parser = argparse.ArgumentParser(
        description="Run Phase 3 guarded self-training experiment and export final classifier."
    )
    parser.add_argument(
        "--extra-unlabeled",
        type=Path,
        default=None,
        help="Optional path to external Excel or CSV file of unlabeled complaints.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    payload = run_semisupervised(
        data_dir=args.data_dir,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        extra_unlabeled_path=args.extra_unlabeled,
    )
    ce = payload["controlled_experiment"]
    ret = payload["retention_decision"]
    print(
        f"Phase 3 complete: sup50_test_f1={ce['supervised_50']['test']['macro_f1']:.4f}, "
        f"self_test_f1={ce['self_trained_50_plus_pseudo']['test']['macro_f1']:.4f}, "
        f"full100_test_f1={ce['full_supervised_100']['test']['macro_f1']:.4f}, "
        f"retained={ret['retained_model']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
