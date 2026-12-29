"""Full 5-Fold Leak-Free Cross-Validation + Missing-Modality Robustness Benchmark for ProductMatch."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from src.stage0_data.attr_extractor import extract_attributes_df
from src.stage0_data.metrics import build_true_groups, compute_pair_metrics, compute_recall_at_k, compute_rowwise_f1
from src.stage1_encoders.tfidf_encoder import encode_tfidf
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
from src.stage3_rerank.modality_dropout import apply_modality_dropout, get_modality_cols
from src.stage4_graph.post_process import (
    correlation_cluster_post_process,
    graph_post_process,
    tune_correlation_clustering,
    tune_threshold,
)


def _to_pid_map(df_f: pd.DataFrame, scores: np.ndarray, pids: list[str]):
    preds = {}
    conflicts = set()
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art-dir", type=Path, default=Path("models/productmatch_deploy"))
    ap.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    args = ap.parse_args()

    t0 = time.time()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    art_dir = args.art_dir
    df = pd.read_parquet(art_dir / "train_folds.parquet")
    E_img_raw = np.load(art_dir / "oof_img_emb.npy").astype(np.float32)
    E_txt_raw = np.load(art_dir / "oof_txt_emb.npy").astype(np.float32)

    folds = df["fold"].to_numpy()
    pids = df["posting_id"].tolist()
    phash = df["image_phash"].fillna("").astype(str).tolist()
    labels_grp = df["label_group"].tolist()

    print(f"Loaded {len(df):,} products across {len(np.unique(folds))} folds from {art_dir}.")
    attr_df = extract_attributes_df(df)
    attrs = attr_df.to_dict(orient="records")
    E_tfidf, X_word, X_char = encode_tfidf(
        df["title"],
        word_max_features=cfg["stage1"]["tfidf_max_features"],
        char_max_features=cfg["stage1"]["tfidf_max_features"],
        return_components=True,
    )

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
    print(f"Stage 2+3 features ready in {time.time()-t0:.1f}s | pairs={len(feats):,} | features={len(FEAT_COLS)}")

    s3 = cfg["stage3"]
    seed = cfg["seed"]
    p_s3_oof = np.zeros(len(feats), dtype=np.float32)
    p_s3_noimg = np.zeros(len(feats), dtype=np.float32)
    p_s3_notxt = np.zeros(len(feats), dtype=np.float32)
    img_cols, txt_cols = get_modality_cols(FEAT_COLS)

    for f in range(5):
        t_f = time.time()
        val_f = (f + 1) % 5
        tr_folds = [x for x in range(5) if x not in (f, val_f)]
        tr_sub = feats[np.isin(u_folds, tr_folds)]
        es_sub = feats[u_folds == val_f]
        te_mask = (u_folds == f)
        te_sub = feats.loc[te_mask]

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
        p_s3_oof[te_mask] = model.predict_proba(te_sub[FEAT_COLS])[:, 1].astype(np.float32)

        X_ni = te_sub[FEAT_COLS].copy()
        X_ni[img_cols] = np.nan
        X_ni["is_img_missing"] = 1.0
        p_s3_noimg[te_mask] = model.predict_proba(X_ni)[:, 1].astype(np.float32)

        X_nt = te_sub[FEAT_COLS].copy()
        X_nt[txt_cols] = np.nan
        X_nt["is_txt_missing"] = 1.0
        p_s3_notxt[te_mask] = model.predict_proba(X_nt)[:, 1].astype(np.float32)
        print(f"  Stage 3 Fold {f} OOF done in {time.time()-t_f:.1f}s")

    print("Building Stage 3.5 Graph-Meta features...")
    meta_all = build_graph_meta_features(feats, p_s3_oof, n_nodes=len(df))
    act_mask = active_meta_mask(meta_all)
    y_all = feats["label"].to_numpy()
    p_s35_oof = np.zeros(len(feats), dtype=np.float32)

    for f in range(5):
        val_f = (f + 1) % 5
        tr_mask = np.isin(u_folds, [x for x in range(5) if x not in (f, val_f)]) & act_mask
        es_mask = (u_folds == val_f) & act_mask
        te_mask = (u_folds == f)
        meta_model = train_graph_meta_stacker(
            meta_all.loc[tr_mask], y_all[tr_mask],
            meta_all.loc[es_mask], y_all[es_mask],
            seed=seed + f, use_ensemble=True,
        )
        p_s35_oof[te_mask] = predict_graph_meta(meta_model, meta_all.loc[te_mask].reset_index(drop=True))

    fold_results = []
    for f in range(5):
        tune_f = (f + 1) % 5
        df_tune, df_eval = df[df["fold"] == tune_f], df[df["fold"] == f]
        tune_true, eval_true = build_true_groups(df_tune), build_true_groups(df_eval)
        tune_pids, eval_pids = df_tune["posting_id"].tolist(), df_eval["posting_id"].tolist()

        tp3, tc3, _ = _to_pid_map(feats[u_folds == tune_f], p_s3_oof[u_folds == tune_f], pids)
        ep3, ec3, en3 = _to_pid_map(feats[u_folds == f], p_s3_oof[u_folds == f], pids)
        bt3, _ = tune_threshold(tp3, tc3, tune_true, tune_pids, tau_min=0.50, tau_max=0.90, tau_steps=17, tau_soft=0.35, prune_conflicts=False, missing_reverse=0.0)
        m_s3_cc = compute_pair_metrics(eval_true, graph_post_process(ep3, ec3, eval_pids, tau=bt3, tau_soft=0.35, prune_conflicts=False, missing_reverse=0.0))

        tp35, tc35, _ = _to_pid_map(feats[u_folds == tune_f], p_s35_oof[u_folds == tune_f], pids)
        ep35, ec35, _ = _to_pid_map(feats[u_folds == f], p_s35_oof[u_folds == f], pids)
        bt35, _ = tune_threshold(tp35, tc35, tune_true, tune_pids, tau_min=0.50, tau_max=0.90, tau_steps=17, tau_soft=0.40, prune_conflicts=False, missing_reverse=0.0)
        m_s35_cc = compute_pair_metrics(eval_true, graph_post_process(ep35, ec35, eval_pids, tau=bt35, tau_soft=0.40, prune_conflicts=False, missing_reverse=0.0))

        bp_hac, _ = tune_correlation_clustering(tp35, tc35, tune_true, tune_pids, missing_reverse=0.0)
        m_s35_hac = compute_pair_metrics(
            eval_true,
            correlation_cluster_post_process(ep35, ec35, eval_pids, **bp_hac, missing_reverse=0.0),
        )

        tp_ni, tc_ni, _ = _to_pid_map(feats[u_folds == tune_f], p_s3_noimg[u_folds == tune_f], pids)
        ep_ni, ec_ni, _ = _to_pid_map(feats[u_folds == f], p_s3_noimg[u_folds == f], pids)
        bt_ni, _ = tune_threshold(tp_ni, tc_ni, tune_true, tune_pids, tau_min=0.35, tau_max=0.85, tau_steps=11, tau_soft=0.25, prune_conflicts=False, missing_reverse=0.0)
        f1_noimg = compute_rowwise_f1(eval_true, graph_post_process(ep_ni, ec_ni, eval_pids, tau=bt_ni, tau_soft=0.25, prune_conflicts=False, missing_reverse=0.0))

        tp_nt, tc_nt, _ = _to_pid_map(feats[u_folds == tune_f], p_s3_notxt[u_folds == tune_f], pids)
        ep_nt, ec_nt, _ = _to_pid_map(feats[u_folds == f], p_s3_notxt[u_folds == f], pids)
        bt_nt, _ = tune_threshold(tp_nt, tc_nt, tune_true, tune_pids, tau_min=0.35, tau_max=0.85, tau_steps=11, tau_soft=0.25, prune_conflicts=False, missing_reverse=0.0)
        f1_notxt = compute_rowwise_f1(eval_true, graph_post_process(ep_nt, ec_nt, eval_pids, tau=bt_nt, tau_soft=0.25, prune_conflicts=False, missing_reverse=0.0))

        rec_k = compute_recall_at_k(eval_true, en3)
        row = {
            "fold": f, "n_products": len(df_eval), "recall_at_k": rec_k,
            "s3_cc_rowf1": m_s3_cc["rowwise_f1"],
            "s35_cc_rowf1": m_s35_cc["rowwise_f1"], "s35_cc_pairf1": m_s35_cc["pair_f1"],
            "s35_hac_rowf1": m_s35_hac["rowwise_f1"], "s35_hac_pairf1": m_s35_hac["pair_f1"],
            "s35_hac_prec": m_s35_hac["precision"], "s35_hac_rec": m_s35_hac["recall"],
            "noimg_rowf1": f1_noimg, "notxt_rowf1": f1_notxt,
        }
        fold_results.append(row)
        print(
            f"Fold {f}: R@K={rec_k:.4f} | S3_CC={m_s3_cc['rowwise_f1']:.4f} | "
            f"S3.5_CC={m_s35_cc['rowwise_f1']:.4f} | S3.5_HAC={m_s35_hac['rowwise_f1']:.4f} "
            f"| NoImg={f1_noimg:.4f} | NoTxt={f1_notxt:.4f}"
        )

    res_df = pd.DataFrame(fold_results)
    summary = {k: float(res_df[k].mean()) for k in res_df.columns if k not in ("fold", "n_products")}
    out_dir = Path("reports")
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "cv5_results.json", "w", encoding="utf-8") as f:
        json.dump({"folds": fold_results, "mean": summary, "elapsed_sec": round(time.time() - t0, 1)}, f, indent=2)
    print(f"\nSaved reports/cv5_results.json in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
