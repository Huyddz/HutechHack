"""Chặng 4 (Kaggle GPU-first): Retrain & calibrate ProductMatch v6 on full 84,605-item Gallery.

Covers:
  - Unified FEAT_COLS_V6 schema (brand, model, type, battery_mah, units_per_pack, pack_count, ram, variant/network tiers, identity_sufficient)
  - Normalized [0, 1] TF-IDF (0.5 * word + 0.5 * char)
  - Multi-source AA-HNM (strict group-aware split, zero leakage):
      * PriceRunner: near-miss models (Galaxy S10 vs S7/S9)
      * Shopee: device vs accessory (phone vs case / lens protector)
      * ProMaPen: pack/count variants (80ct vs 110ct, Pack of 1 vs Pack of 2)
      * ABO: brand & product_type conflicts
  - LightGBM + CatBoost (+ XGBoost when installed) + per-mode (clean/no_img/no_txt) calibration
  - Safety rule: NEVER overwrites live v3 bundle with v4 27k; outputs models/productmatch_v6_84k/ + zip.

Run on Kaggle GPU:
    !pip install -q faiss-cpu catboost xgboost lightgbm
    !python kaggle/train_v6_identity_84k.py
"""
import argparse
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.stage0_data.attr_extractor import (
    PARSER_SCHEMA_VERSION,
    extract_attributes_df,
    normalize_search_text,
)
from src.stage0_data.metrics import build_true_groups, compute_pair_metrics, compute_recall_at_k
from src.stage2_retrieval.candidate_gen import build_multimodal_embeddings, generate_candidates_with_context
from src.stage2_retrieval.query_expansion import alpha_query_expansion
from src.stage3_rerank.aa_hnm import sample_aa_hnm
from src.stage3_rerank.feat_eng import FEAT_COLS_V6, build_features_df
from src.stage3_rerank.gbdt_trainer import train_iterative_reranker
from src.stage3_rerank.modality_dropout import apply_modality_dropout, get_modality_cols
from src.stage4_graph.post_process import correlation_cluster_post_process, tune_correlation_clustering


def _auto_find(name: str, root: str = "/kaggle/input") -> str:
    p = Path(root)
    hits = sorted(h for h in p.rglob(name) if h.is_file()) if p.exists() else []
    return str(hits[0]) if hits else ""


def _resolve(local_path: str, filename: str) -> str:
    return local_path if os.path.isfile(local_path) else _auto_find(filename)


def _save_family(model, out_dir: Path, prefix: str) -> dict[str, str]:
    sub = model.models if hasattr(model, "models") else [model]
    saved: dict[str, str] = {}
    for m in sub:
        cls = type(m).__name__.lower()
        if "lgbm" in cls or "lightgbm" in cls:
            fn = f"{prefix}_lgb.txt"
            m.booster_.save_model(str(out_dir / fn))
            saved["lgb"] = fn
        elif "catboost" in cls:
            fn = f"{prefix}_cat.cbm"
            m.save_model(str(out_dir / fn))
            saved["cat"] = fn
        elif "xgb" in cls:
            fn = f"{prefix}_xgb.ubj"
            m.save_model(str(out_dir / fn))
            saved["xgb"] = fn
    return saved


def _collect_multisource_hard_neg_weights(df: pd.DataFrame, u_arr: np.ndarray, v_arr: np.ndarray, y_arr: np.ndarray, feats: pd.DataFrame) -> np.ndarray:
    """Boost AA-HNM weights on the 4 target failure modes across all sources."""
    src = df["source"].fillna("shopee").astype(str).to_numpy() if "source" in df.columns else np.full(len(df), "shopee")
    w = np.ones(len(feats), dtype=np.float32)
    is_neg = y_arr == 0
    src_u = src[u_arr]
    # PriceRunner: near-miss models (Galaxy S10 vs S7/S9)
    w[is_neg & (src_u == "pricerunner") & ((feats["near_miss_code"].to_numpy() > 0) | (feats["code_conflict"].to_numpy() > 0))] *= 2.5
    # Shopee: device vs accessory (phone vs case/lens protector)
    w[is_neg & (src_u == "shopee") & (feats["type_conflict"].to_numpy() > 0)] *= 2.5
    # ProMaPen: pack/count variants (80ct vs 110ct, Pack of 1 vs 2)
    w[is_neg & (src_u == "promapen") & ((feats["units_per_pack_conflict"].to_numpy() > 0) | (feats["pack_count_conflict"].to_numpy() > 0))] *= 3.0
    # ABO: brand & product type conflicts
    w[is_neg & (src_u == "abo") & ((feats["brand_conflict"].to_numpy() > 0) | (feats["type_conflict"].to_numpy() > 0))] *= 2.5
    return w


def _fit_norm_tfidf(titles: list[str], max_features: int = 35_000):
    texts = [normalize_search_text(t).lower().strip() for t in titles]
    w_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=max_features, sublinear_tf=True)
    c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=max_features, sublinear_tf=True)
    xw = normalize(w_vec.fit_transform(texts), norm="l2", axis=1).astype("float32")
    xc = normalize(c_vec.fit_transform(texts), norm="l2", axis=1).astype("float32")
    x_all = normalize(hstack([xw, xc], format="csr"), norm="l2", axis=1).astype("float32")
    return w_vec, c_vec, x_all, xw, xc


def _to_pid_map(df_f: pd.DataFrame, scores: np.ndarray, pids: list[str]):
    preds, conflicts = {}, set()
    nbrs: dict[str, set[str]] = {}
    hc_arr = df_f["num_hard_conflict"].to_numpy()
    for u, v, sc, hc in zip(df_f["u"].to_numpy(), df_f["v"].to_numpy(), scores, hc_arr):
        pu, pv = pids[int(u)], pids[int(v)]
        preds[(pu, pv)] = float(sc)
        nbrs.setdefault(pu, set()).add(pv)
        if hc >= 1:
            conflicts.add((min(pu, pv), max(pu, pv)))
    return preds, conflicts, nbrs


def _build_unified_extra_feats(
    unified_dir: str,
    art_dir: str,
    w_vec,
    c_vec,
    img_cols: list[str],
    txt_cols: list[str],
) -> tuple[pd.DataFrame, dict]:
    """Load real-embedding ABO/ProMaPen explicit pairs and PriceRunner text-only pairs from unified_v6."""
    items_p = _resolve(f"{unified_dir}/unified_items_84k.parquet", "unified_items_84k.parquet")
    pairs_p = _resolve(f"{unified_dir}/unified_labeled_pairs.parquet", "unified_labeled_pairs.parquet")
    g_img_p = _resolve(f"{art_dir}/gallery_img_emb.npy", "gallery_img_emb.npy")
    g_txt_p = _resolve(f"{art_dir}/gallery_txt_emb.npy", "gallery_txt_emb.npy")
    if not (items_p and pairs_p and g_img_p and g_txt_p):
        return pd.DataFrame(), {}

    u_df = pd.read_parquet(items_p)
    p_df = pd.read_parquet(pairs_p)
    E_img_g = np.load(g_img_p).astype(np.float32)
    E_txt_g = np.load(g_txt_p).astype(np.float32)
    assert len(u_df) == len(E_img_g) == len(E_txt_g), "Unified items/embeddings length mismatch."
    assert (np.linalg.norm(E_txt_g, axis=1) > 1e-5).all(), "Zero/missing real E5 embeddings in gallery."

    # 1. Explicit ABO/ProMaPen pairs (use ground-truth label column directly — never label_group equality)
    used_nodes = sorted(set(p_df["u"].tolist()) | set(p_df["v"].tolist()))
    node_map = {orig: i for i, orig in enumerate(used_nodes)}
    sub_df = u_df.iloc[used_nodes].reset_index(drop=True)
    sub_attrs = extract_attributes_df(sub_df).to_dict(orient="records")
    sub_texts = [normalize_search_text(t).lower().strip() for t in sub_df["title"].fillna("").tolist()]
    xw = normalize(w_vec.transform(sub_texts), norm="l2", axis=1).astype("float32")
    xc = normalize(c_vec.transform(sub_texts), norm="l2", axis=1).astype("float32")
    x_all = normalize(hstack([xw, xc], format="csr"), norm="l2", axis=1).astype("float32")
    sub_img = E_img_g[used_nodes]
    sub_txt = E_txt_g[used_nodes]
    sub_mm = build_multimodal_embeddings(sub_img, sub_txt)
    sub_ph = sub_df["image_phash"].fillna("").astype(str).tolist()
    sub_has_img = sub_df["has_img"].fillna(False).to_numpy(dtype=bool)

    pair_list = [(node_map[int(u)], node_map[int(v)]) for u, v in zip(p_df["u"], p_df["v"])]
    ext_feats = build_features_df(
        pair_list, sub_img, sub_txt, x_all, sub_ph, sub_attrs,
        labels=p_df["label"].astype(int).tolist(),
        tol=0.02, E_img_raw=sub_img, E_txt_raw=sub_txt, E_mm=sub_mm,
        X_word=xw, X_char=xc,
    )
    # Mark rows where either endpoint lacks real SigLIP2 image embeddings as is_img_missing = 1
    miss_img = np.array([not (sub_has_img[u] and sub_has_img[v]) for u, v in pair_list], dtype=bool)
    if miss_img.any():
        ext_feats.loc[miss_img, img_cols] = np.nan
        ext_feats.loc[miss_img, "is_img_missing"] = 1.0
    ext_feats["fold"] = p_df["fold"].astype(int).to_numpy()
    ext_feats["source"] = p_df["source"].astype(str).to_numpy()
    stats = {
        "explicit_pairs": int(len(ext_feats)),
        "by_source": {k: int(v) for k, v in p_df["source"].value_counts().to_dict().items()},
        "missing_img_pairs": int(miss_img.sum()),
    }
    return ext_feats, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art-dir", default="models/productmatch_deploy_v3")
    ap.add_argument("--unified-dir", default="data/processed/unified_v6")
    ap.add_argument("--out-dir", default="models/productmatch_v6_84k")
    ap.add_argument("--use-unified-pairs", action="store_true", help="Include real-embedding ABO/ProMaPen explicit pairs during training & eval.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path("/kaggle/working/productmatch_v6_84k") if Path("/kaggle/working").exists() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_p = _resolve(f"{args.art_dir}/train_folds.parquet", "train_folds.parquet")
    img_p = _resolve(f"{args.art_dir}/oof_img_emb.npy", "oof_img_emb.npy")
    txt_p = _resolve(f"{args.art_dir}/oof_txt_emb.npy", "oof_txt_emb.npy")
    cfg_p = _resolve(f"{args.art_dir}/system_config.json", "system_config.json")
    if not (train_p and img_p and txt_p and cfg_p):
        raise FileNotFoundError("Mount productmatchv3 (train_folds.parquet, oof_img_emb.npy, oof_txt_emb.npy, system_config.json)")

    src_cfg = json.loads(Path(cfg_p).read_text(encoding="utf-8"))
    df = pd.read_parquet(train_p)
    E_img_raw = np.load(img_p).astype(np.float32)
    E_txt_raw = np.load(txt_p).astype(np.float32)

    # Guardrails: never train on fake/SVD embeddings, missing groups, or label_group==posting_id fallbacks
    assert len(df) == len(E_img_raw) == len(E_txt_raw), (len(df), len(E_img_raw), len(E_txt_raw))
    assert not df["label_group"].isna().any(), "Null label_group found; exclude ungrouped pair datasets from group equality labels."
    singleton_id_ratio = float((df["label_group"].astype(str) == df["posting_id"].astype(str)).mean())
    assert singleton_id_ratio < 0.05, f"label_group==posting_id ratio {singleton_id_ratio:.2%} too high (fake singleton groups corrupt labels/F1)."
    assert int(df.groupby("label_group")["fold"].nunique().max()) == 1, "Group leakage detected: label_group spans multiple folds."
    assert (np.linalg.norm(E_img_raw, axis=1) > 1e-5).all() and (np.linalg.norm(E_txt_raw, axis=1) > 1e-5).all(), "Zero/missing OOF embeddings detected."
    if "emb_source" in df.columns:
        assert (df["emb_source"].astype(str) == "oof").all(), "Non-OOF/SVD embeddings detected in training input."

    folds = df["fold"].to_numpy()
    pids = df["posting_id"].astype(str).tolist()
    phash = df["image_phash"].fillna("").astype(str).tolist()
    labels_grp = df["label_group"].tolist()

    # Check full 84,605 gallery alignment safety
    gal_p = _resolve(f"{args.art_dir}/gallery.parquet", "gallery.parquet")
    gal_count = len(pd.read_parquet(gal_p, columns=["posting_id"])) if gal_p else 0
    if gal_count and gal_count < 80_000:
        print(f"WARNING: gallery.parquet has {gal_count:,} rows (<84,605). Do NOT replace live v3 bundle with a 27k subset!")

    attrs = extract_attributes_df(df).to_dict(orient="records")
    w_vec, c_vec, E_tfidf, X_word, X_char = _fit_norm_tfidf(df["title"].tolist())
    joblib.dump({"word": w_vec, "char": c_vec}, out_dir / "tfidf_vectorizers.joblib")

    E_img_qe = alpha_query_expansion(E_img_raw, k=3, alpha=3.0, tau_qe=0.75, folds=folds)
    E_txt_qe = alpha_query_expansion(E_txt_raw, k=3, alpha=3.0, tau_qe=0.75, folds=folds)
    E_mm_qe = alpha_query_expansion(build_multimodal_embeddings(E_img_raw, E_txt_raw), k=4, alpha=3.0, tau_qe=0.70, folds=folds)

    cands, ctx = generate_candidates_with_context(
        E_img_qe, E_txt_qe, E_tfidf, phash,
        K_img=50, K_txt=50, K_tfidf=35, K_mm=50, E_mm=E_mm_qe, max_hamming=4, folds=folds,
    )
    feats = build_features_df(
        cands, E_img_qe, E_txt_qe, E_tfidf, phash, attrs,
        labels=[int(labels_grp[u] == labels_grp[v]) for u, v in cands],
        tol=0.02, E_img_raw=E_img_raw, E_txt_raw=E_txt_raw, E_mm=E_mm_qe,
        X_word=X_word, X_char=X_char, retrieval_ctx=ctx,
    )
    u_folds = folds[feats["u"].to_numpy()]
    val_mask, test_mask = (u_folds == 3), (u_folds == 4)
    img_cols, txt_cols = get_modality_cols(FEAT_COLS_V6)
    print(f"Features ready in {time.time()-t0:.1f}s | pairs={len(feats):,} | feats={len(FEAT_COLS_V6)} | gallery={gal_count:,}", flush=True)

    # Optional: load real-embedding ABO/ProMaPen explicit pairs (zero TruncatedSVD, zero fake groups)
    ext_feats, ext_stats = pd.DataFrame(), {}
    if args.use_unified_pairs:
        ext_feats, ext_stats = _build_unified_extra_feats(args.unified_dir, args.art_dir, w_vec, c_vec, img_cols, txt_cols)
        if len(ext_feats):
            print(f"Loaded unified extra explicit pairs: {ext_stats}", flush=True)

    p_val_modes = {m: np.zeros(int(val_mask.sum()), dtype=np.float32) for m in ("clean", "no_img", "no_txt")}
    p_test_clean = np.zeros(int(test_mask.sum()), dtype=np.float32)
    ext_test_mask = (ext_feats["fold"].to_numpy() == 4) if len(ext_feats) else np.zeros(0, dtype=bool)
    p_ext_test = np.zeros(int(ext_test_mask.sum()), dtype=np.float32)
    saved_models = []

    for f in (0, 1, 2):
        tr_sub = feats[np.isin(u_folds, [x for x in (0, 1, 2) if x != f])]
        es_sub = feats[u_folds == f]
        tr_s = sample_aa_hnm(tr_sub, lam=0.4, neg_pos_ratio=10, beta=0.5, seed=args.seed + f)
        ms_w = _collect_multisource_hard_neg_weights(df, tr_s["u"].to_numpy(), tr_s["v"].to_numpy(), tr_s["label"].to_numpy(), tr_s)
        tr_s["sample_weight"] = tr_s.get("sample_weight", 1.0) * ms_w
        tr_s = apply_modality_dropout(tr_s, p_drop_img=0.12, p_drop_txt=0.12, seed=args.seed + f, mode="augment")

        if len(ext_feats):
            ef_tr = ext_feats[np.isin(ext_feats["fold"].to_numpy(), [x for x in (0, 1, 2) if x != f])].copy()
            if len(ef_tr):
                ef_tr["sample_weight"] = np.where(
                    (ef_tr["source"] == "promapen") & (ef_tr["label"] == 0), 3.0,
                    np.where((ef_tr["source"] == "abo") & (ef_tr["label"] == 0), 2.5, 1.5),
                ).astype(np.float32)
                tr_s = pd.concat([tr_s, ef_tr[FEAT_COLS_V6 + ["label", "sample_weight"]]], ignore_index=True)

        model = train_iterative_reranker(
            tr_s, es_sub, FEAT_COLS_V6, backend="ensemble",
            n_estimators=1200, learning_rate=0.04, num_leaves=63,
            seed=args.seed + f, iterative_hard_mining=False,
        )
        saved_models.append({"fold": f, **_save_family(model, out_dir, f"stage3_v6_fold{f}")})

        Xv = feats.loc[val_mask, FEAT_COLS_V6]
        p_val_modes["clean"] += model.predict_proba(Xv)[:, 1].astype(np.float32) / 3.0
        Xv_ni = Xv.copy(); Xv_ni[img_cols] = np.nan; Xv_ni["is_img_missing"] = 1.0
        p_val_modes["no_img"] += model.predict_proba(Xv_ni)[:, 1].astype(np.float32) / 3.0
        Xv_nt = Xv.copy(); Xv_nt[txt_cols] = np.nan; Xv_nt["is_txt_missing"] = 1.0
        p_val_modes["no_txt"] += model.predict_proba(Xv_nt)[:, 1].astype(np.float32) / 3.0
        p_test_clean += model.predict_proba(feats.loc[test_mask, FEAT_COLS_V6])[:, 1].astype(np.float32) / 3.0
        if len(p_ext_test):
            p_ext_test += model.predict_proba(ext_feats.loc[ext_test_mask, FEAT_COLS_V6])[:, 1].astype(np.float32) / 3.0

    # Per-mode threshold calibration on Val Fold 3
    val_df_p, test_df_p = df[df["fold"] == 3], df[df["fold"] == 4]
    val_true, test_true = build_true_groups(val_df_p), build_true_groups(test_df_p)
    val_pids, test_pids = val_df_p["posting_id"].astype(str).tolist(), test_df_p["posting_id"].astype(str).tolist()
    tau_by_mode, val_f1_by_mode = {}, {}
    for m in ("clean", "no_img", "no_txt"):
        vp, vc, _ = _to_pid_map(feats.loc[val_mask], p_val_modes[m], pids)
        best_p, best_f1 = tune_correlation_clustering(vp, vc, val_true, val_pids, missing_reverse=0.0)
        tau_by_mode[m] = round(float(best_p["tau_edge"]), 3)
        val_f1_by_mode[m] = round(float(best_f1), 4)

    tp, tc, tn = _to_pid_map(feats.loc[test_mask], p_test_clean, pids)
    vp_clean, vc_clean, _ = _to_pid_map(feats.loc[val_mask], p_val_modes["clean"], pids)
    best_hac, _ = tune_correlation_clustering(vp_clean, vc_clean, val_true, val_pids, missing_reverse=0.0)
    pred_groups = correlation_cluster_post_process(
        tp, tc, test_pids,
        tau_edge=best_hac["tau_edge"], tau_merge=best_hac["tau_merge"],
        tau_iso_pair=best_hac["tau_iso_pair"], tau_iso_attach=best_hac["tau_iso_attach"],
        conflict_penalty=best_hac["conflict_penalty"], missing_reverse=0.0,
    )
    metrics = compute_pair_metrics(test_true, pred_groups)
    metrics["recall_at_k"] = compute_recall_at_k(test_true, tn)
    metrics["val_f1_by_mode"] = val_f1_by_mode
    metrics["tau_by_mode"] = tau_by_mode
    metrics["test_ap"] = float(average_precision_score(feats.loc[test_mask, "label"].to_numpy(), p_test_clean))
    # Held-out Fold 4 evaluation for ABO/ProMaPen explicit pairs
    ext_eval = {}
    if len(p_ext_test):
        ef_te = ext_feats.loc[ext_test_mask]
        for s_name in sorted(ef_te["source"].unique()):
            sm = (ef_te["source"] == s_name).to_numpy()
            ys = ef_te.loc[sm, "label"].to_numpy()
            ps = p_ext_test[sm]
            ext_eval[s_name] = {
                "pairs": int(sm.sum()),
                "pos": int((ys == 1).sum()),
                "neg": int((ys == 0).sum()),
                "fp_rate_at_075": round(float((ps[ys == 0] >= 0.75).mean()), 4) if (ys == 0).any() else None,
                "ap": round(float(average_precision_score(ys, ps)), 4) if len(np.unique(ys)) == 2 else None,
            }
    metrics["extra_sources_stats"] = ext_stats
    metrics["extra_sources_eval"] = ext_eval
    metrics["elapsed_sec"] = round(time.time() - t0, 1)

    out_cfg = {
        "version": "productmatch_v6_identity_84k",
        "attr_schema_version": PARSER_SCHEMA_VERSION,
        "tfidf_scale": "normalized_0_1",
        "img_model_name": src_cfg["img_model_name"],
        "txt_model_name": src_cfg["txt_model_name"],
        "img_size": src_cfg["img_size"],
        "emb_dim": src_cfg["emb_dim"],
        "stage3_feature_cols": FEAT_COLS_V6,
        "stage3_models": saved_models,
        "tau_by_mode": tau_by_mode,
        "stage4_params": best_hac,
        "val_f1_by_mode": val_f1_by_mode,
        "test_rowwise_f1": round(float(metrics["rowwise_f1"]), 4),
        "expected_gallery_size": 84605,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "system_config.json").write_text(json.dumps(out_cfg, indent=2), encoding="utf-8")

    zip_path = out_dir.parent / "productmatch_v6_identity_84k.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.iterdir()):
            zf.write(p, p.name)
    print(f"DONE in {metrics['elapsed_sec']}s | Test F1={metrics['rowwise_f1']:.4f} | Pair F1={metrics['pair_f1']:.4f} | val_by_mode={val_f1_by_mode} | zip={zip_path}", flush=True)


if __name__ == "__main__":
    main()
