"""Train ProductMatch Optimized (Stage 3 81-feat + Stage 3.5 Graph-Meta + Stage 4 HAC)
directly on models/productmatch_deploy_v3 (SigLIP2-Base + E5-Base OOF embeddings).

Works locally (LGBM+CatBoost) or on Kaggle/Colab (LGBM+CatBoost+XGBoost if installed).
Usage:
    python scripts/train_optimized_v3.py --art-dir models/productmatch_deploy_v3 --out-dir models/productmatch_optimized_v3
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.stage0_data.attr_extractor import extract_attributes_df, normalize_search_text
from src.stage0_data.metrics import build_true_groups, compute_pair_metrics, compute_recall_at_k
from src.stage2_retrieval.candidate_gen import build_multimodal_embeddings, generate_candidates_with_context
from src.stage2_retrieval.query_expansion import alpha_query_expansion
from src.stage3_rerank.aa_hnm import sample_aa_hnm
from src.stage3_rerank.feat_eng import FEAT_COLS, build_features_df
from src.stage3_rerank.gbdt_trainer import train_iterative_reranker
from src.stage3_rerank.graph_meta import (
    active_meta_mask,
    build_graph_meta_features,
    predict_graph_meta,
    train_graph_meta_stacker,
)
from src.stage3_rerank.modality_dropout import apply_modality_dropout
from src.stage4_graph.post_process import correlation_cluster_post_process, tune_correlation_clustering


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


def _to_pid_map(df_f: pd.DataFrame, scores: np.ndarray, pids: list[str]):
    preds, conflicts = {}, set()
    nbrs: dict[str, set[str]] = {}
    for u, v, sc, hc in zip(
        df_f["u"].to_numpy(), df_f["v"].to_numpy(), scores, df_f["num_hard_conflict"].to_numpy()
    ):
        pu, pv = pids[int(u)], pids[int(v)]
        preds[(pu, pv)] = float(sc)
        nbrs.setdefault(pu, set()).add(pv)
        if hc >= 1:
            conflicts.add((min(pu, pv), max(pu, pv)))
    return preds, conflicts, nbrs


def _fit_tfidf(titles: list[str], max_features: int):
    texts = [normalize_search_text(t).lower().strip() for t in titles]
    word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=max_features, sublinear_tf=True)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=max_features, sublinear_tf=True)
    x_w = normalize(word_vec.fit_transform(texts), norm="l2", axis=1).astype("float32")
    x_c = normalize(char_vec.fit_transform(texts), norm="l2", axis=1).astype("float32")
    x_all = normalize(hstack([x_w, x_c], format="csr"), norm="l2", axis=1).astype("float32")
    return word_vec, char_vec, x_all, x_w, x_c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art-dir", type=Path, default=Path("models/productmatch_deploy_v3"))
    ap.add_argument("--out-dir", type=Path, default=Path("models/productmatch_optimized_v3"))
    ap.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    src_cfg = json.loads((args.art_dir / "system_config.json").read_text(encoding="utf-8"))

    df = pd.read_parquet(args.art_dir / "train_folds.parquet")
    E_img_raw = np.load(args.art_dir / "oof_img_emb.npy").astype(np.float32)
    E_txt_raw = np.load(args.art_dir / "oof_txt_emb.npy").astype(np.float32)
    folds = df["fold"].to_numpy()
    pids = df["posting_id"].tolist()
    phash = df["image_phash"].fillna("").astype(str).tolist()
    labels_grp = df["label_group"].tolist()

    print(f"Loaded {len(df):,} products from {args.art_dir} (img={src_cfg['img_model_name']}, txt={src_cfg['txt_model_name']})")
    attrs = extract_attributes_df(df).to_dict(orient="records")
    word_vec, char_vec, E_tfidf, X_word, X_char = _fit_tfidf(df["title"].tolist(), cfg["stage1"]["tfidf_max_features"])
    joblib.dump({"word": word_vec, "char": char_vec}, args.out_dir / "tfidf_vectorizers.joblib")

    s2 = cfg["stage2"]
    E_img_qe = alpha_query_expansion(E_img_raw, k=s2["qe_k"], alpha=s2["qe_alpha"], tau_qe=s2["qe_tau"], folds=folds)
    E_txt_qe = alpha_query_expansion(E_txt_raw, k=s2["qe_k"], alpha=s2["qe_alpha"], tau_qe=s2["qe_tau"], folds=folds)
    E_mm_raw = build_multimodal_embeddings(E_img_raw, E_txt_raw)
    E_mm_qe = alpha_query_expansion(E_mm_raw, k=s2["qe_mm_k"], alpha=s2["qe_alpha"], tau_qe=s2["qe_mm_tau"], folds=folds)

    cands, ctx = generate_candidates_with_context(
        E_img_qe, E_txt_qe, E_tfidf, phash,
        K_img=s2["K_img"], K_txt=s2["K_txt"], K_tfidf=s2["K_tfidf"],
        K_mm=s2["K_mm"], E_mm=E_mm_qe, max_hamming=s2["phash_max_hamming"], folds=folds,
    )
    feats = build_features_df(
        cands, E_img_qe, E_txt_qe, E_tfidf, phash, attrs,
        labels=[int(labels_grp[u] == labels_grp[v]) for u, v in cands],
        tol=cfg["stage0"]["attr_tol"],
        E_img_raw=E_img_raw, E_txt_raw=E_txt_raw, E_mm=E_mm_qe,
        X_word=X_word, X_char=X_char, retrieval_ctx=ctx,
    )
    u_folds = folds[feats["u"].to_numpy()]
    print(f"Stage 2+3 features ready in {time.time() - t0:.1f}s | pairs={len(feats):,} | feats={len(FEAT_COLS)}", flush=True)

    # Train folds 0, 1, 2 (each predicting OOF for the other fold inside 0..2); Val=3; Test=4
    s3, seed = cfg["stage3"], cfg["seed"]
    p_s3 = np.zeros(len(feats), dtype=np.float32)
    val_mask = u_folds == 3
    test_mask = u_folds == 4
    stage3_saved = []

    for f in (0, 1, 2):
        tf = time.time()
        tr_sub = feats[np.isin(u_folds, [x for x in (0, 1, 2) if x != f])]
        es_sub = feats[u_folds == f]
        tr_s = sample_aa_hnm(
            tr_sub, lam=s3["aa_hnm_lambda"], neg_pos_ratio=s3["neg_pos_ratio"],
            beta=s3["conflict_weight_beta"], seed=seed + f,
        )
        tr_s = apply_modality_dropout(
            tr_s, p_drop_img=s3["p_drop_img"], p_drop_txt=s3["p_drop_txt"],
            seed=seed + f, mode=s3["dropout_mode"],
        )
        model = train_iterative_reranker(
            tr_s, es_sub, FEAT_COLS, backend=s3["gbdt_backend"],
            n_estimators=s3["n_estimators"], learning_rate=s3["learning_rate"],
            num_leaves=s3["num_leaves"], seed=seed + f, iterative_hard_mining=False,
        )
        stage3_saved.append({"fold": f, **_save_family(model, args.out_dir, f"stage3_fold{f}")})
        p_s3[u_folds == f] = model.predict_proba(es_sub[FEAT_COLS])[:, 1].astype(np.float32)
        p_s3[val_mask] += model.predict_proba(feats.loc[val_mask, FEAT_COLS])[:, 1].astype(np.float32) / 3.0
        p_s3[test_mask] += model.predict_proba(feats.loc[test_mask, FEAT_COLS])[:, 1].astype(np.float32) / 3.0
        print(f"  Stage 3 fold {f} saved in {time.time() - tf:.1f}s -> {stage3_saved[-1]}", flush=True)

    print("Building Stage 3.5 Graph-Meta features...", flush=True)
    meta_all = build_graph_meta_features(feats, p_s3, n_nodes=len(df))
    act_mask = active_meta_mask(meta_all)
    y_all = feats["label"].to_numpy()
    tr_m = np.isin(u_folds, [0, 1, 2]) & act_mask
    va_m = val_mask & act_mask
    meta_model = train_graph_meta_stacker(
        meta_all.loc[tr_m], y_all[tr_m], meta_all.loc[va_m], y_all[va_m], seed=seed, use_ensemble=True
    )
    stage35_saved = _save_family(meta_model, args.out_dir, "stage35_meta")
    p_s35_val = predict_graph_meta(meta_model, meta_all.loc[val_mask])
    p_s35_test = predict_graph_meta(meta_model, meta_all.loc[test_mask])

    val_df_p = df[df["fold"] == 3]
    test_df_p = df[df["fold"] == 4]
    val_true = build_true_groups(val_df_p)
    test_true = build_true_groups(test_df_p)
    val_pids = val_df_p["posting_id"].tolist()
    test_pids = test_df_p["posting_id"].tolist()

    val_preds, val_conf, _ = _to_pid_map(feats.loc[val_mask], p_s35_val, pids)
    test_preds, test_conf, test_nbrs = _to_pid_map(feats.loc[test_mask], p_s35_test, pids)
    best_params, val_f1 = tune_correlation_clustering(val_preds, val_conf, val_true, val_pids, missing_reverse=0.0)
    pred_groups = correlation_cluster_post_process(
        test_preds, test_conf, test_pids,
        tau_edge=best_params["tau_edge"], tau_merge=best_params["tau_merge"],
        tau_iso_pair=best_params["tau_iso_pair"], tau_iso_attach=best_params["tau_iso_attach"],
        conflict_penalty=best_params["conflict_penalty"],
        max_cluster_size=cfg["stage4"].get("max_cluster_size", 50),
        missing_reverse=0.0,
    )
    m = compute_pair_metrics(test_true, pred_groups)
    m["recall_at_k"] = compute_recall_at_k(test_true, test_nbrs)
    m["val_rowwise_f1"] = float(val_f1)
    m["val_ap"] = float(average_precision_score(y_all[val_mask], p_s35_val))
    m["test_ap"] = float(average_precision_score(y_all[test_mask], p_s35_test))
    m["stage4_params"] = best_params
    m["elapsed_sec"] = round(time.time() - t0, 1)

    out_cfg = {
        "version": "productmatch_optimized_v3_siglip2",
        "backbone_source": str(args.art_dir),
        "img_model_name": src_cfg["img_model_name"],
        "txt_model_name": src_cfg["txt_model_name"],
        "img_size": src_cfg["img_size"],
        "img_norm_mean": src_cfg.get("img_norm_mean", [0.5, 0.5, 0.5]),
        "img_norm_std": src_cfg.get("img_norm_std", [0.5, 0.5, 0.5]),
        "emb_dim": src_cfg["emb_dim"],
        "stage2": s2,
        "stage3_feature_cols": FEAT_COLS,
        "stage35_meta_cols": list(meta_all.columns),
        "stage3_models": stage3_saved,
        "stage35_models": stage35_saved,
        "stage4_params": best_params,
        "val_rowwise_f1": round(float(val_f1), 4),
        "test_rowwise_f1": round(float(m["rowwise_f1"]), 4),
        "test_pair_f1": round(float(m["pair_f1"]), 4),
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    (args.out_dir / "system_config.json").write_text(json.dumps(out_cfg, indent=2), encoding="utf-8")
    print(f"DONE in {m['elapsed_sec']}s | Test Row-wise F1={m['rowwise_f1']:.4f} | Pair F1={m['pair_f1']:.4f} | Recall@K={m['recall_at_k']:.4f}", flush=True)


if __name__ == "__main__":
    main()
