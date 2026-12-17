"""Phase 4 novelty detection, three-way routing, and candidate cluster discovery."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize

from features import UNICODE_WORD_TOKEN_PATTERN
from text_utils import normalize_complaint_text, word_count


RANDOM_STATE = 42
SHORT_TEXT_WORD_THRESHOLD = 3
MIN_POOL_FOR_CLUSTERING = 6
MIN_CLUSTER_SIZE = 4
MIN_CLUSTER_COHESION = 0.25

STATUS_EXISTING = "Existing Category"
STATUS_REVIEW = "Review Recommended"
STATUS_NEW_CANDIDATE = "Potential New Category"

DEVA_WORD_TOKEN_PATTERN = r"(?u)[\w\u0900-\u097F]+"

CLUSTERING_STOPWORDS: list[str] = sorted(
    set(ENGLISH_STOP_WORDS)
    | {
        # English / call-center boilerplate
        "consumer", "customer", "kindly", "check", "please", "pls", "sir", "madam",
        "issue", "problem", "complaint", "regarding", "facing", "unable", "getting",
        "since", "today", "yesterday", "days", "month", "date", "ref", "number",
        "mobile", "call", "account", "showing", "coming", "working", "properly",
        "done", "still", "also", "but", "and", "the", "for", "with", "from",
        "this", "that", "have", "has", "not", "are", "was", "very", "into",
        # Hinglish
        "ke", "ka", "ki", "ko", "me", "mein", "se", "par", "pe", "hai", "h", "ho",
        "raha", "rahi", "rahe", "gya", "gaya", "gayi", "hua", "hui", "nahi", "nhi",
        "nahin", "inka", "inke", "inki", "unka", "unke", "unki", "anusar", "anusaar",
        "bol", "bata", "diya", "diye", "kar", "hain", "abhi", "tak", "bhi", "aur",
        "ya", "woh", "ye", "yeh", "tha", "thi", "hoga", "pa", "paa", "rha", "rhi",
        "kiya", "kiye", "kr", "plz",
        # Devanagari
        "है", "हैं", "रहा", "रही", "रहे", "नहीं", "का", "की", "के", "को", "में", "से",
        "पर", "हो", "गया", "गई", "हुआ", "हुई", "भी", "और", "अब", "तक", "किया",
        "उपभोक्ता", "अनुसार", "कृपया", "जांच",
    }
)


@dataclass(frozen=True)
class RouterThresholds:
    """Calibrated thresholds for the three-way complaint router."""

    accept_prob: float
    accept_margin: float
    min_similarity: float
    val_accepted_coverage_pct: float
    val_accepted_accuracy_pct: float


@dataclass(frozen=True)
class ClusterGroupInfo:
    """Aggregated metadata for a qualifying candidate new-category cluster."""

    candidate_id: str
    complaint_count: int
    mean_cohesion: float
    top_keywords: list[str]
    top_existing_predictions: list[str]
    mean_confidence: float
    mean_similarity: float
    candidate_status: str = "Candidate (Unconfirmed)"


def extract_fitted_feature_transformer(model: Any) -> Any:
    """Extract the fitted TF-IDF FeatureUnion from the calibrated classifier."""
    if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
        est = model.calibrated_classifiers_[0].estimator
        if hasattr(est, "named_steps") and "features" in est.named_steps:
            return est.named_steps["features"]
    if hasattr(model, "named_steps") and "features" in model.named_steps:
        return model.named_steps["features"]
    raise ValueError("Could not locate fitted 'features' transformer inside classifier.")


def build_reference_index(
    model: Any,
    train_texts: pd.Series,
) -> tuple[Any, NearestNeighbors]:
    """Build L2-normalized TF-IDF NearestNeighbors reference index on train.csv."""
    feature_transformer = extract_fitted_feature_transformer(model)
    train_matrix = feature_transformer.transform(train_texts.fillna("").astype(str))
    train_norm = normalize(train_matrix, norm="l2")
    nn_index = NearestNeighbors(n_neighbors=5, metric="cosine")
    nn_index.fit(train_norm)
    return feature_transformer, nn_index


def compute_novelty_diagnostics(
    texts: pd.Series,
    model: Any,
    feature_transformer: Any,
    nn_index: NearestNeighbors,
) -> pd.DataFrame:
    """Compute probability uncertainty, lexical novelty, and word count diagnostics."""
    norm_texts = texts.apply(normalize_complaint_text)
    word_counts = norm_texts.apply(word_count).to_numpy(dtype=int)

    probs = model.predict_proba(norm_texts)
    classes = np.asarray(model.classes_, dtype=object)
    n_classes = probs.shape[1]

    sorted_probs = np.sort(probs, axis=1)
    top1_prob = sorted_probs[:, -1]
    top2_prob = sorted_probs[:, -2] if n_classes >= 2 else np.zeros_like(top1_prob)
    prob_margin = top1_prob - top2_prob
    top1_pred = classes[np.argmax(probs, axis=1)]

    safe_probs = np.clip(probs, 1e-12, 1.0)
    entropy = -np.sum(safe_probs * np.log(safe_probs), axis=1)
    max_entropy = float(np.log(max(n_classes, 2)))
    norm_entropy = np.clip(entropy / max_entropy, 0.0, 1.0)

    X_vec = normalize(feature_transformer.transform(norm_texts), norm="l2")
    dists, _ = nn_index.kneighbors(X_vec, n_neighbors=1)
    max_train_similarity = np.clip(1.0 - dists[:, 0], 0.0, 1.0)

    return pd.DataFrame(
        {
            "cleaned_text": norm_texts.to_numpy(),
            "word_count": word_counts,
            "top_existing_prediction": top1_pred,
            "top1_prob": np.round(top1_prob, 6),
            "prob_margin": np.round(prob_margin, 6),
            "norm_entropy": np.round(norm_entropy, 6),
            "max_train_similarity": np.round(max_train_similarity, 6),
        }
    )


def calibrate_router_thresholds(
    val_diag: pd.DataFrame,
    y_val: pd.Series,
) -> RouterThresholds:
    """Calibrate routing thresholds strictly on val.csv targeting >=93% precision."""
    valid_mask = val_diag["word_count"].to_numpy() >= SHORT_TEXT_WORD_THRESHOLD
    val_sims = val_diag.loc[valid_mask, "max_train_similarity"].to_numpy()
    sim_q05 = float(np.quantile(val_sims, 0.05)) if len(val_sims) > 0 else 0.35
    min_sim = round(max(0.30, min(0.45, sim_q05)), 2)

    y_arr = y_val.astype(str).to_numpy()
    preds = val_diag["top_existing_prediction"].astype(str).to_numpy()
    t1 = val_diag["top1_prob"].to_numpy()
    mg = val_diag["prob_margin"].to_numpy()
    sim = val_diag["max_train_similarity"].to_numpy()

    best_cfg: Optional[tuple[float, float, float, float]] = None
    for target_acc in (0.93, 0.90):
        for p_thr in (0.55, 0.60, 0.65, 0.70):
            for m_thr in (0.20, 0.25, 0.30):
                acc_mask = valid_mask & (t1 >= p_thr) & (mg >= m_thr) & (sim >= min_sim)
                cov = float(np.mean(acc_mask))
                if cov == 0.0:
                    continue
                acc = float(np.mean(preds[acc_mask] == y_arr[acc_mask]))
                if acc >= target_acc:
                    candidate = (cov, acc, p_thr, m_thr)
                    if best_cfg is None or (candidate[0], candidate[1]) > (
                        best_cfg[0],
                        best_cfg[1],
                    ):
                        best_cfg = candidate
        if best_cfg is not None:
            break

    if best_cfg is None:
        p_thr, m_thr = 0.60, 0.20
        acc_mask = valid_mask & (t1 >= p_thr) & (mg >= m_thr) & (sim >= min_sim)
        cov = float(np.mean(acc_mask))
        acc = float(np.mean(preds[acc_mask] == y_arr[acc_mask])) if np.any(acc_mask) else 0.0
    else:
        cov, acc, p_thr, m_thr = best_cfg

    return RouterThresholds(
        accept_prob=p_thr,
        accept_margin=m_thr,
        min_similarity=min_sim,
        val_accepted_coverage_pct=round(cov * 100.0, 2),
        val_accepted_accuracy_pct=round(acc * 100.0, 2),
    )


def _build_pool_tfidf(texts: pd.Series) -> tuple[Any, TfidfVectorizer]:
    """Build L2-normalized word+char TF-IDF matrix for uncertain/unfamiliar pool."""
    n_pool = len(texts)
    min_df_word = 2 if n_pool >= 15 else 1
    min_df_char = 3 if n_pool >= 15 else 1

    def _fit_union(w_df: int, c_df: int, use_stop: bool = True) -> tuple[Any, TfidfVectorizer]:
        word_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=w_df,
            stop_words=CLUSTERING_STOPWORDS if use_stop else None,
            token_pattern=DEVA_WORD_TOKEN_PATTERN,
        )
        char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=c_df,
        )
        union = FeatureUnion([("word", word_vec), ("char_wb", char_vec)])
        mat = union.fit_transform(texts.fillna("").astype(str))
        return normalize(mat, norm="l2"), word_vec

    try:
        mat, word_vec = _fit_union(min_df_word, min_df_char, use_stop=True)
        if mat.shape[1] == 0:
            raise ValueError("Empty vocabulary")
        return mat, word_vec
    except ValueError:
        try:
            return _fit_union(1, 1, use_stop=True)
        except ValueError:
            return _fit_union(1, 1, use_stop=False)


def _compute_cluster_cohesion(X_norm: Any, member_indices: np.ndarray) -> float:
    """Compute mean cosine similarity of cluster members to the L2-normalized centroid."""
    if len(member_indices) == 0:
        return 0.0
    sub = X_norm[member_indices]
    centroid = np.asarray(sub.mean(axis=0))
    norm_val = float(np.linalg.norm(centroid))
    if norm_val == 0.0:
        return 0.0
    centroid = centroid / norm_val
    sims = np.asarray(sub.dot(centroid.T)).ravel()
    return float(np.mean(sims))


def _extract_top_keywords(
    texts: pd.Series,
    member_indices: np.ndarray,
    top_n: int = 5,
) -> list[str]:
    """Extract top descriptive word n-grams for a cluster (boilerplate-filtered)."""
    sub_texts = texts.iloc[member_indices].fillna("").astype(str)
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
        stop_words=CLUSTERING_STOPWORDS,
        token_pattern=DEVA_WORD_TOKEN_PATTERN,
    )
    try:
        mat = vec.fit_transform(sub_texts)
    except ValueError:
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            token_pattern=DEVA_WORD_TOKEN_PATTERN,
        )
        try:
            mat = vec.fit_transform(sub_texts)
        except ValueError:
            return []
    mean_scores = np.asarray(mat.mean(axis=0)).ravel()
    terms = np.asarray(vec.get_feature_names_out())
    top_idx = np.argsort(mean_scores)[::-1][:top_n]
    return [str(terms[i]) for i in top_idx if mean_scores[i] > 0]


def _qualify_clusters(
    raw_labels: np.ndarray,
    X_norm: Any,
    pool_diag: pd.DataFrame,
    min_cluster_size: int = MIN_CLUSTER_SIZE,
    min_cohesion: float = MIN_CLUSTER_COHESION,
) -> tuple[np.ndarray, list[ClusterGroupInfo], dict[str, Any]]:
    """Apply Section 6.4 qualification guard to raw cluster labels."""
    unique_clusters = sorted(c for c in set(raw_labels.tolist()) if c != -1)
    qualifying_raw: list[tuple[int, int, float]] = []
    rejected_count = 0

    for cid in unique_clusters:
        members = np.where(raw_labels == cid)[0]
        size = int(len(members))
        cohesion = _compute_cluster_cohesion(X_norm, members)
        if size >= min_cluster_size and cohesion >= min_cohesion:
            qualifying_raw.append((cid, size, cohesion))
        else:
            rejected_count += 1

    qualifying_raw.sort(key=lambda item: (item[1], item[2]), reverse=True)
    raw_to_cand: dict[int, str] = {}
    groups: list[ClusterGroupInfo] = []
    assigned_cand_ids = np.full(len(raw_labels), "", dtype=object)

    for rank_idx, (cid, size, cohesion) in enumerate(qualifying_raw, start=1):
        cand_id = f"CAND-{rank_idx:02d}"
        raw_to_cand[cid] = cand_id
        members = np.where(raw_labels == cid)[0]
        assigned_cand_ids[members] = cand_id

        top_kw = _extract_top_keywords(pool_diag["cleaned_text"], members, top_n=5)
        top_preds = (
            pool_diag.iloc[members]["top_existing_prediction"]
            .value_counts()
            .head(3)
            .index.astype(str)
            .tolist()
        )
        groups.append(
            ClusterGroupInfo(
                candidate_id=cand_id,
                complaint_count=size,
                mean_cohesion=round(cohesion, 4),
                top_keywords=top_kw,
                top_existing_predictions=top_preds,
                mean_confidence=round(float(pool_diag.iloc[members]["top1_prob"].mean()), 4),
                mean_similarity=round(
                    float(pool_diag.iloc[members]["max_train_similarity"].mean()), 4
                ),
            )
        )

    stats = {
        "raw_clusters_found": len(unique_clusters),
        "qualifying_candidate_groups": len(groups),
        "rejected_clusters": rejected_count,
        "clustered_candidate_rows": int(np.sum(assigned_cand_ids != "")),
        "unclustered_or_rejected_rows": int(np.sum(assigned_cand_ids == "")),
    }
    return assigned_cand_ids, groups, stats


def run_kmeans_discovery(
    X_norm: Any,
    pool_diag: pd.DataFrame,
    fixed_k: Optional[int] = None,
) -> dict[str, Any]:
    """Run Method A (TF-IDF + K-Means) across k sweep or fixed k."""
    n_pool = len(pool_diag)
    max_k = min(8, max(2, n_pool // 5))
    if fixed_k is not None:
        k_values = [min(fixed_k, max(2, n_pool - 1))]
    else:
        k_values = list(range(2, min(max_k, n_pool - 1) + 1))

    best_result: Optional[dict[str, Any]] = None
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_norm)
        sil = (
            float(silhouette_score(X_norm, labels, metric="cosine"))
            if 2 <= len(set(labels.tolist())) < n_pool
            else -1.0
        )
        cand_ids, groups, q_stats = _qualify_clusters(labels, X_norm, pool_diag)
        score_key = (len(groups) > 0, sil)
        if best_result is None or score_key > (
            best_result["qualifying_candidate_groups"] > 0,
            best_result["silhouette_cosine"],
        ):
            best_result = {
                "method": "kmeans",
                "params": {"k": int(k)},
                "silhouette_cosine": round(sil, 4),
                "noise_ratio": round(
                    q_stats["unclustered_or_rejected_rows"] / max(n_pool, 1), 4
                ),
                "raw_labels": labels,
                "candidate_ids": cand_ids,
                "groups": groups,
                **q_stats,
            }
    assert best_result is not None
    return best_result


def run_dbscan_discovery(
    X_norm: Any,
    pool_diag: pd.DataFrame,
    fixed_params: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run Method B (TF-IDF + DBSCAN cosine) across eps/min_samples sweep or fixed config."""
    n_pool = len(pool_diag)
    if fixed_params is not None:
        configs = [(float(fixed_params["eps"]), int(fixed_params["min_samples"]))]
    else:
        configs = [
            (eps, ms)
            for eps in (0.35, 0.45, 0.55, 0.65, 0.75)
            for ms in (3, 4, 5)
        ]

    best_result: Optional[dict[str, Any]] = None
    for eps, min_samples in configs:
        db = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine")
        labels = db.fit_predict(X_norm)
        non_noise_mask = labels != -1
        non_noise_labels = labels[non_noise_mask]
        unique_non_noise = set(non_noise_labels.tolist())
        noise_ratio = float(np.mean(labels == -1))

        if len(unique_non_noise) >= 2 and np.sum(non_noise_mask) > len(unique_non_noise):
            sil = float(
                silhouette_score(
                    X_norm[non_noise_mask], non_noise_labels, metric="cosine"
                )
            )
        else:
            sil = -1.0

        cand_ids, groups, q_stats = _qualify_clusters(labels, X_norm, pool_diag)
        max_cluster_share = (
            max((g.complaint_count for g in groups), default=0) / max(n_pool, 1)
        )
        # Favor configs with >=1 qualifying candidate pocket, balanced noise (15%-85%),
        # and no giant catch-all cluster (>75% of the pool).
        not_giant = max_cluster_share <= 0.75
        balanced_noise = 0.15 <= noise_ratio <= 0.85
        score_key = (
            len(groups) >= 2 and not_giant and balanced_noise,
            len(groups) >= 1 and not_giant and balanced_noise,
            len(groups) >= 1 and not_giant,
            round(sil, 4),
            -abs(noise_ratio - 0.5),
        )
        if best_result is None or score_key > best_result["_score_key"]:
            best_result = {
                "_score_key": score_key,
                "method": "dbscan",
                "params": {"eps": float(eps), "min_samples": int(min_samples)},
                "silhouette_cosine": round(sil, 4),
                "noise_ratio": round(noise_ratio, 4),
                "raw_labels": labels,
                "candidate_ids": cand_ids,
                "groups": groups,
                **q_stats,
            }

    assert best_result is not None
    best_result.pop("_score_key", None)
    return best_result


def route_and_discover(
    diag_df: pd.DataFrame,
    thresholds: RouterThresholds,
    selected_method: str,
    method_params: dict[str, Any],
) -> tuple[pd.DataFrame, list[ClusterGroupInfo]]:
    """Apply three-way routing and candidate cluster discovery to a diagnostic table."""
    n_rows = len(diag_df)
    statuses = np.full(n_rows, STATUS_REVIEW, dtype=object)
    reasons = np.full(n_rows, "", dtype=object)
    cand_ids = np.full(n_rows, "", dtype=object)

    wc = diag_df["word_count"].to_numpy()
    t1 = diag_df["top1_prob"].to_numpy()
    mg = diag_df["prob_margin"].to_numpy()
    sim = diag_df["max_train_similarity"].to_numpy()

    short_mask = wc < SHORT_TEXT_WORD_THRESHOLD
    accept_mask = (
        (~short_mask)
        & (t1 >= thresholds.accept_prob)
        & (mg >= thresholds.accept_margin)
        & (sim >= thresholds.min_similarity)
    )
    pool_mask = (~short_mask) & (~accept_mask)

    statuses[short_mask] = STATUS_REVIEW
    reasons[short_mask] = "Insufficient text (<3 words)"

    statuses[accept_mask] = STATUS_EXISTING
    reasons[accept_mask] = "No"

    pool_indices = np.where(pool_mask)[0]
    for idx in pool_indices:
        parts: list[str] = []
        if sim[idx] < thresholds.min_similarity:
            parts.append("Low lexical familiarity to training data")
        if t1[idx] < thresholds.accept_prob or mg[idx] < thresholds.accept_margin:
            parts.append("Low confidence / narrow class margin")
        reasons[idx] = "; ".join(parts) if parts else "Uncertain prediction"

    candidate_groups: list[ClusterGroupInfo] = []
    if len(pool_indices) >= MIN_POOL_FOR_CLUSTERING:
        pool_diag = diag_df.iloc[pool_indices].reset_index(drop=True)
        X_pool, _ = _build_pool_tfidf(pool_diag["cleaned_text"])
        if selected_method == "dbscan":
            effective_params = method_params if len(pool_indices) >= 80 else None
            res = run_dbscan_discovery(X_pool, pool_diag, fixed_params=effective_params)
        else:
            effective_k = method_params.get("k") if len(pool_indices) >= 80 else None
            res = run_kmeans_discovery(X_pool, pool_diag, fixed_k=effective_k)

        pool_cand_ids = res["candidate_ids"]
        candidate_groups = res["groups"]
        for local_i, global_i in enumerate(pool_indices):
            cid = str(pool_cand_ids[local_i])
            if cid:
                statuses[global_i] = STATUS_NEW_CANDIDATE
                cand_ids[global_i] = cid
                reasons[global_i] = (
                    f"{reasons[global_i]}; grouped into {cid} (Candidate Unconfirmed)"
                )
            else:
                reasons[global_i] = f"{reasons[global_i]} (unclustered / diffuse)"
    else:
        for global_i in pool_indices:
            reasons[global_i] = f"{reasons[global_i]} (pool < {MIN_POOL_FOR_CLUSTERING})"

    routed = diag_df.copy()
    routed["Classification_Status"] = statuses
    routed["Review_Recommendation"] = reasons
    routed["Candidate_Cluster_ID"] = cand_ids
    return routed, candidate_groups


def _compute_posthoc_purity(
    raw_labels: np.ndarray,
    true_labels: pd.Series,
    candidate_ids: np.ndarray,
) -> dict[str, Any]:
    """Offline-only post-hoc homogeneity/purity check on discovered clusters."""
    mask = candidate_ids != ""
    if not np.any(mask):
        return {"candidate_purity_pct": None, "rare_rows_in_candidates": 0}
    sub_cands = candidate_ids[mask]
    sub_true = true_labels.iloc[mask].astype(str).to_numpy()
    correct = 0
    for cid in set(sub_cands.tolist()):
        c_true = sub_true[sub_cands == cid]
        _, counts = np.unique(c_true, return_counts=True)
        correct += int(np.max(counts))
    return {
        "candidate_purity_pct": round((correct / len(sub_true)) * 100.0, 2),
        "rows_in_candidates": int(len(sub_true)),
    }


def run_offline_validation(
    data_dir: Path,
    models_dir: Path,
    reports_dir: Path,
) -> dict[str, Any]:
    """Calibrate thresholds on val.csv, compare K-Means vs DBSCAN, and export artifacts."""
    final_model = joblib.load(models_dir / "final_classifier.joblib")
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    rare_df = pd.read_csv(data_dir / "rare_novelty_pool.csv")

    feature_transformer, nn_index = build_reference_index(
        final_model, train_df["cleaned_text"].astype(str)
    )

    # 1. Calibrate thresholds strictly on val.csv
    val_diag = compute_novelty_diagnostics(
        val_df["cleaned_text"].astype(str), final_model, feature_transformer, nn_index
    )
    thresholds = calibrate_router_thresholds(val_diag, val_df["normalized_category"])

    # 2. Combined offline evaluation set: test.csv (familiar) + rare_novelty_pool.csv (unseen)
    test_eval_df = test_df[["COMPLAINT_NO", "cleaned_text", "normalized_category"]].copy()
    test_eval_df["pool_origin"] = "familiar_test"
    rare_eval_df = rare_df[["COMPLAINT_NO", "cleaned_text", "normalized_category"]].copy()
    rare_eval_df["pool_origin"] = "unseen_rare"
    eval_df = pd.concat([test_eval_df, rare_eval_df], ignore_index=True)

    eval_diag = compute_novelty_diagnostics(
        eval_df["cleaned_text"].astype(str), final_model, feature_transformer, nn_index
    )
    eval_diag["pool_origin"] = eval_df["pool_origin"].to_numpy()
    eval_diag["true_category"] = eval_df["normalized_category"].astype(str).to_numpy()

    wc = eval_diag["word_count"].to_numpy()
    t1 = eval_diag["top1_prob"].to_numpy()
    mg = eval_diag["prob_margin"].to_numpy()
    sim = eval_diag["max_train_similarity"].to_numpy()

    short_mask = wc < SHORT_TEXT_WORD_THRESHOLD
    accept_mask = (
        (~short_mask)
        & (t1 >= thresholds.accept_prob)
        & (mg >= thresholds.accept_margin)
        & (sim >= thresholds.min_similarity)
    )
    pool_mask = (~short_mask) & (~accept_mask)
    pool_diag = eval_diag.loc[pool_mask].reset_index(drop=True)

    X_pool, _ = _build_pool_tfidf(pool_diag["cleaned_text"])
    kmeans_res = run_kmeans_discovery(X_pool, pool_diag)
    dbscan_res = run_dbscan_discovery(X_pool, pool_diag)

    kmeans_purity = _compute_posthoc_purity(
        kmeans_res["raw_labels"], pool_diag["true_category"], kmeans_res["candidate_ids"]
    )
    dbscan_purity = _compute_posthoc_purity(
        dbscan_res["raw_labels"], pool_diag["true_category"], dbscan_res["candidate_ids"]
    )

    # Empirical method selection: favor DBSCAN if it cleanly isolates >=1 dense pocket
    # while leaving scattered ambiguous rows in Review Recommended (15%-85% noise).
    db_ok = (
        dbscan_res["qualifying_candidate_groups"] >= 1
        and 0.15 <= dbscan_res["noise_ratio"] <= 0.85
    )
    if db_ok:
        selected_method = "dbscan"
        selected_res = dbscan_res
        selection_reason = (
            "DBSCAN cleanly isolated dense unfamiliar pockets into qualifying candidate clusters "
            "while leaving scattered ambiguous complaints in Review Recommended without forcing "
            "diffuse points into catch-all clusters."
        )
    else:
        selected_method = "kmeans"
        selected_res = kmeans_res
        selection_reason = (
            "DBSCAN collapsed to near-total noise or an overly broad cluster on the combined "
            "evaluation pool; K-Means with strict minimum size (>=4) and cohesion (>=0.25) "
            "filtering produced better-separated qualifying candidate groups."
        )

    # Route using the selected method for breakdown tables
    routed_eval, candidate_groups = route_and_discover(
        eval_diag,
        thresholds=thresholds,
        selected_method=selected_method,
        method_params=selected_res["params"],
    )
    routed_eval["pool_origin"] = eval_diag["pool_origin"].to_numpy()
    routed_eval["true_category"] = eval_diag["true_category"].to_numpy()

    def _origin_breakdown(origin: str) -> dict[str, Any]:
        sub = routed_eval[routed_eval["pool_origin"] == origin]
        total = len(sub)
        counts = {
            st: int((sub["Classification_Status"] == st).sum())
            for st in (STATUS_EXISTING, STATUS_REVIEW, STATUS_NEW_CANDIDATE)
        }
        pcts = {
            st: round(counts[st] / max(total, 1) * 100.0, 2)
            for st in (STATUS_EXISTING, STATUS_REVIEW, STATUS_NEW_CANDIDATE)
        }
        acc_existing: Optional[float] = None
        if origin == "familiar_test" and counts[STATUS_EXISTING] > 0:
            ex_sub = sub[sub["Classification_Status"] == STATUS_EXISTING]
            acc_existing = round(
                float(
                    (
                        ex_sub["top_existing_prediction"].astype(str)
                        == ex_sub["true_category"].astype(str)
                    ).mean()
                )
                * 100.0,
                2,
            )
        return {
            "total": total,
            "counts": counts,
            "pcts": pcts,
            "existing_category_accuracy_pct": acc_existing,
        }

    familiar_bd = _origin_breakdown("familiar_test")
    rare_bd = _origin_breakdown("unseen_rare")

    # Persist production novelty artifacts
    artifacts = {
        "feature_transformer": feature_transformer,
        "nn_index": nn_index,
        "thresholds": asdict(thresholds),
        "selected_method": selected_method,
        "method_params": selected_res["params"],
        "min_cluster_size": MIN_CLUSTER_SIZE,
        "min_cluster_cohesion": MIN_CLUSTER_COHESION,
        "min_pool_for_clustering": MIN_POOL_FOR_CLUSTERING,
        "short_text_word_threshold": SHORT_TEXT_WORD_THRESHOLD,
    }
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts, models_dir / "novelty_artifacts.joblib")

    novelty_meta = {
        "thresholds": asdict(thresholds),
        "selected_method": selected_method,
        "method_params": selected_res["params"],
        "selection_reason": selection_reason,
        "min_cluster_size": MIN_CLUSTER_SIZE,
        "min_cluster_cohesion": MIN_CLUSTER_COHESION,
        "train_reference_rows": int(len(train_df)),
    }
    (models_dir / "novelty_metadata.json").write_text(
        json.dumps(novelty_meta, indent=2), encoding="utf-8"
    )

    metrics_payload = {
        "thresholds": asdict(thresholds),
        "eval_pool_summary": {
            "familiar_test_rows": int(len(test_df)),
            "unseen_rare_rows": int(len(rare_df)),
            "uncertain_unfamiliar_pool_rows": int(len(pool_diag)),
        },
        "routing_breakdown": {
            "familiar_test": familiar_bd,
            "unseen_rare": rare_bd,
        },
        "clustering_comparison": {
            "kmeans": {
                "params": kmeans_res["params"],
                "raw_clusters_found": kmeans_res["raw_clusters_found"],
                "qualifying_candidate_groups": kmeans_res["qualifying_candidate_groups"],
                "rejected_clusters": kmeans_res["rejected_clusters"],
                "clustered_candidate_rows": kmeans_res["clustered_candidate_rows"],
                "unclustered_or_rejected_rows": kmeans_res["unclustered_or_rejected_rows"],
                "noise_ratio": kmeans_res["noise_ratio"],
                "silhouette_cosine": kmeans_res["silhouette_cosine"],
                "posthoc_purity": kmeans_purity,
            },
            "dbscan": {
                "params": dbscan_res["params"],
                "raw_clusters_found": dbscan_res["raw_clusters_found"],
                "qualifying_candidate_groups": dbscan_res["qualifying_candidate_groups"],
                "rejected_clusters": dbscan_res["rejected_clusters"],
                "clustered_candidate_rows": dbscan_res["clustered_candidate_rows"],
                "unclustered_or_rejected_rows": dbscan_res["unclustered_or_rejected_rows"],
                "noise_ratio": dbscan_res["noise_ratio"],
                "silhouette_cosine": dbscan_res["silhouette_cosine"],
                "posthoc_purity": dbscan_purity,
            },
            "selected_method": selected_method,
            "selection_reason": selection_reason,
        },
        "candidate_groups": [asdict(g) for g in candidate_groups],
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "phase4_novelty_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    (reports_dir / "phase4_novelty_report.md").write_text(
        _build_phase4_report(metrics_payload), encoding="utf-8"
    )
    return metrics_payload


def _build_phase4_report(payload: dict[str, Any]) -> str:
    """Format aggregated Phase 4 validation report (zero raw text or PII)."""
    thr = payload["thresholds"]
    fam = payload["routing_breakdown"]["familiar_test"]
    rare = payload["routing_breakdown"]["unseen_rare"]
    comp = payload["clustering_comparison"]
    km = comp["kmeans"]
    db = comp["dbscan"]

    lines: list[str] = [
        "# Phase 4 New-Category Discovery & Three-Way Routing Report",
        "",
        "## Calibrated Router Thresholds (Tuned Strictly on `val.csv`)",
        f"- **Minimum Calibrated Confidence (`accept_prob`):** >= {thr['accept_prob']:.2f}",
        f"- **Minimum Top-1 vs Top-2 Margin (`accept_margin`):** >= {thr['accept_margin']:.2f}",
        f"- **Minimum Training Cosine Similarity (`min_similarity`):** >= {thr['min_similarity']:.2f}",
        f"- **Validation Accepted Coverage / Accuracy:** {thr['val_accepted_coverage_pct']:.2f}% / {thr['val_accepted_accuracy_pct']:.2f}%",
        "",
        "## Three-Way Routing Breakdown (`test.csv` Familiar vs `rare_novelty_pool.csv` Unseen)",
        "",
        "| Evaluation Slice | Total | Existing Category | Review Recommended | Potential New Category | Existing-Category Accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| `test.csv` (Familiar) | {fam['total']} | "
            f"{fam['counts'][STATUS_EXISTING]} ({fam['pcts'][STATUS_EXISTING]:.1f}%) | "
            f"{fam['counts'][STATUS_REVIEW]} ({fam['pcts'][STATUS_REVIEW]:.1f}%) | "
            f"{fam['counts'][STATUS_NEW_CANDIDATE]} ({fam['pcts'][STATUS_NEW_CANDIDATE]:.1f}%) | "
            f"{fam['existing_category_accuracy_pct']:.2f}% |"
        ),
        (
            f"| `rare_novelty_pool.csv` (Unseen Rare) | {rare['total']} | "
            f"{rare['counts'][STATUS_EXISTING]} ({rare['pcts'][STATUS_EXISTING]:.1f}%) | "
            f"{rare['counts'][STATUS_REVIEW]} ({rare['pcts'][STATUS_REVIEW]:.1f}%) | "
            f"{rare['counts'][STATUS_NEW_CANDIDATE]} ({rare['pcts'][STATUS_NEW_CANDIDATE]:.1f}%) | "
            f"N/A (unseen classes) |"
        ),
        "",
        "## Candidate Discovery Comparison: Method A (K-Means) vs Method B (DBSCAN)",
        f"- **Uncertain / Unfamiliar Pool Size:** {payload['eval_pool_summary']['uncertain_unfamiliar_pool_rows']} rows",
        f"- **Selected Production Method:** `{comp['selected_method']}`",
        f"- **Selection Rationale:** {comp['selection_reason']}",
        "",
        "| Method | Best Params | Raw Clusters | Qualifying Candidates | Rejected Clusters | Candidate Rows | Review/Noise Rows | Noise Ratio | Cosine Silhouette | Post-Hoc Purity |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for name, block in (("Method A: K-Means", km), ("Method B: DBSCAN", db)):
        pur = block["posthoc_purity"]["candidate_purity_pct"]
        pur_str = f"{pur:.2f}%" if pur is not None else "N/A"
        lines.append(
            f"| {name} | `{json.dumps(block['params'])}` | {block['raw_clusters_found']} | "
            f"{block['qualifying_candidate_groups']} | {block['rejected_clusters']} | "
            f"{block['clustered_candidate_rows']} | {block['unclustered_or_rejected_rows']} | "
            f"{block['noise_ratio']:.2f} | {block['silhouette_cosine']:.4f} | {pur_str} |"
        )

    lines.extend(["", "## Qualifying Candidate Groups (Selected Method)", ""])
    if payload["candidate_groups"]:
        lines.extend(
            [
                "| Candidate ID | Status | Count | Cohesion | Top Keywords | Top Existing Predictions | Mean Conf / Sim |",
                "| --- | --- | ---: | ---: | --- | --- | --- |",
            ]
        )
        for g in payload["candidate_groups"]:
            kws = ", ".join(g["top_keywords"][:5])
            preds = "; ".join(g["top_existing_predictions"][:2])
            lines.append(
                f"| `{g['candidate_id']}` | {g['candidate_status']} | {g['complaint_count']} | "
                f"{g['mean_cohesion']:.4f} | `{kws}` | `{preds}` | "
                f"{g['mean_confidence']:.3f} / {g['mean_similarity']:.3f} |"
            )
    else:
        lines.append("No clusters passed the qualification guard (`size >= 4` and `cohesion >= 0.25`).")

    lines.extend(
        [
            "",
            "## Honest Limitations & Safeguards (Section 6.5)",
            "- Rare unseen categories with only 1–3 examples cannot satisfy `min_cluster_size >= 4` and are intentionally routed to `Review Recommended` rather than forced into synthetic clusters.",
            "- Familiar but overlapping or ambiguously worded complaints (e.g., disconnection vs. reconnection subtypes) may enter `Review Recommended` or candidate pools when confidence margin is narrow.",
            "- All discovered groups carry `Candidate (Unconfirmed)` status and require human analyst authorization before promotion to the official category taxonomy.",
            "",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for Phase 4 offline validation."""
    parser = argparse.ArgumentParser(
        description="Run Phase 4 novelty routing & clustering offline validation."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    payload = run_offline_validation(
        data_dir=args.data_dir,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
    )
    comp = payload["clustering_comparison"]
    fam = payload["routing_breakdown"]["familiar_test"]
    rare = payload["routing_breakdown"]["unseen_rare"]
    print(
        f"Phase 4 complete: method={comp['selected_method']}, "
        f"familiar_existing_acc={fam['existing_category_accuracy_pct']}%, "
        f"rare_flagged_pct={100.0 - rare['pcts'][STATUS_EXISTING]:.1f}%, "
        f"candidate_groups={len(payload['candidate_groups'])}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
