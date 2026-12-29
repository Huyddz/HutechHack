import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from src.stage0_data.attr_extractor import extract_attributes_df
from src.stage0_data.metrics import build_true_groups, compute_pair_metrics, compute_recall_at_k
from src.stage0_data.noise_simulator import simulate_noise
from src.stage0_data.split import make_folds
from src.stage1_encoders.tfidf_encoder import encode_tfidf
from src.stage2_retrieval.candidate_gen import (
    build_multimodal_embeddings,
    generate_candidates,
    generate_candidates_with_context,
)
from src.stage2_retrieval.query_expansion import alpha_query_expansion
from src.stage3_rerank.aa_hnm import sample_aa_hnm
from src.stage3_rerank.feat_eng import FEAT_COLS, build_features_df
from src.stage3_rerank.gbdt_trainer import _logit, _sigmoid, train_iterative_reranker
from src.stage3_rerank.graph_meta import (
    active_meta_mask,
    build_graph_meta_features,
    predict_graph_meta,
    train_graph_meta_stacker,
)
from src.stage3_rerank.modality_dropout import apply_modality_dropout
from src.stage4_graph.post_process import (
    correlation_cluster_post_process,
    graph_post_process,
    tune_correlation_clustering,
    tune_threshold,
)


def _make_synthetic_dataset(seed: int = 42, n_products: int = 100, dim: int = 64):
    """Build synthetic multimodal product groups with unit/tier/SKU variant hard negatives."""
    rng = np.random.default_rng(seed)
    brands = ["Samsung", "Apple", "Sony", "Logitech", "Anker", "Xiaomi"]
    items = [
        ("Phone", [("128GB", "Pro"), ("256GB", "Pro"), ("128GB", "Lite")], "a54"),
        ("Powerbank", [("10000mAh", "Mini"), ("20000mAh", "Max")], "pb20"),
        ("Coffee", [("500g", "1pack"), ("1kg", "1pack"), ("500g", "2pcs")], "cf10"),
        ("Serum", [("50ml", "Plus"), ("100ml", "Plus")], "sr50"),
    ]

    rows = []
    img_vecs, txt_vecs = [], []
    pid_counter = 0

    for p_idx in range(n_products):
        brand = brands[p_idx % len(brands)]
        cat, variants, base_code = items[p_idx % len(items)]
        base_img = rng.normal(size=dim)
        base_img /= np.linalg.norm(base_img)
        base_txt = rng.normal(size=dim)
        base_txt /= np.linalg.norm(base_txt)

        for v_idx, (spec, tier) in enumerate(variants[:2]):
            grp_id = f"grp_{p_idx}_{v_idx}"
            phash_base = int(rng.integers(0, 2**63 - 1, dtype=np.uint64))
            n_copies = int(rng.integers(2, 6))
            for c_idx in range(n_copies):
                code = f"{base_code}{p_idx % 10}v{v_idx}"
                title = f"{brand} {cat} {code} {spec} {tier} official"
                if c_idx % 2 == 1 and spec == "1000g":
                    title = title.replace("1000g", "1kg")
                iv = base_img + rng.normal(scale=0.14 if v_idx == 0 else 0.16, size=dim)
                tv = base_txt + rng.normal(scale=0.15, size=dim)
                iv /= np.linalg.norm(iv)
                tv /= np.linalg.norm(tv)
                flip_mask = int(1 << int(rng.integers(0, 16))) if c_idx % 2 == 0 else 0
                phash = f"{phash_base ^ flip_mask:016x}"
                rows.append({
                    "posting_id": f"p_{pid_counter:05d}",
                    "image": f"img_{pid_counter:05d}.jpg",
                    "image_phash": phash,
                    "title": title,
                    "label_group": grp_id,
                })
                img_vecs.append(iv.astype(np.float32))
                txt_vecs.append(tv.astype(np.float32))
                pid_counter += 1

    df = pd.DataFrame(rows)
    E_img = np.vstack(img_vecs)
    E_txt = np.vstack(txt_vecs)

    df_noisy = simulate_noise(df, img_drop_rate=0.12, txt_corrupt_rate=0.12, seed=seed)
    drop_img = df_noisy["is_img_dropped"].to_numpy() == 1
    if drop_img.any():
        noise_vecs = rng.normal(size=(int(drop_img.sum()), dim)).astype(np.float32)
        noise_vecs /= np.linalg.norm(noise_vecs, axis=1, keepdims=True)
        E_img[drop_img] = noise_vecs
    df["title"] = df_noisy["title"]
    return df, E_img, E_txt


def _load_real_data(raw_csv: Path, img_emb_path: Path, txt_emb_path: Path):
    df = pd.read_parquet(raw_csv) if raw_csv.suffix == ".parquet" else pd.read_csv(raw_csv)
    E_img = np.load(img_emb_path).astype(np.float32)
    E_txt = np.load(txt_emb_path).astype(np.float32)
    return df, E_img, E_txt


def _evaluate_config(
    name: str,
    val_preds: dict,
    test_preds: dict,
    val_conflicts: set,
    test_conflicts: set,
    val_true: dict,
    test_true: dict,
    val_pids: list,
    test_pids: list,
    test_cand_nbrs: dict,
    cfg: dict,
    prune_conflicts: bool,
    tau_soft: float | None,
    use_correlation_cluster: bool = False,
) -> dict:
    s4 = cfg["stage4"]
    if use_correlation_cluster:
        best_params, _ = tune_correlation_clustering(
            val_preds, val_conflicts, val_true, val_pids, missing_reverse=0.0
        )
        pred_groups = correlation_cluster_post_process(
            test_preds, test_conflicts, test_pids,
            tau_edge=best_params["tau_edge"],
            tau_merge=best_params["tau_merge"],
            tau_iso_pair=best_params["tau_iso_pair"],
            tau_iso_attach=best_params["tau_iso_attach"],
            conflict_penalty=best_params["conflict_penalty"],
            max_cluster_size=s4.get("max_cluster_size", 50),
            missing_reverse=0.0,
        )
        best_tau = float(best_params["tau_edge"])
    else:
        best_tau, _ = tune_threshold(
            val_preds,
            val_conflicts,
            val_true,
            val_pids,
            tau_min=s4["tau_min"],
            tau_max=s4["tau_max"],
            tau_steps=s4["tau_steps"],
            tau_soft=tau_soft,
            prune_conflicts=prune_conflicts,
            missing_reverse=0.0,
        )
        pred_groups = graph_post_process(
            test_preds,
            test_conflicts,
            test_pids,
            tau=best_tau,
            tau_soft=tau_soft,
            prune_conflicts=prune_conflicts,
            missing_reverse=0.0,
        )
    metrics = compute_pair_metrics(test_true, pred_groups)
    metrics["recall_at_k"] = compute_recall_at_k(test_true, test_cand_nbrs)
    metrics["best_tau"] = best_tau
    metrics["config"] = name
    return metrics


def _pairs_to_pid_map(df_feats: pd.DataFrame, scores: np.ndarray, pids: list[str], use_hard_conflict: bool = True):
    conf_col = "num_hard_conflict" if (use_hard_conflict and "num_hard_conflict" in df_feats.columns) else "num_conflict"
    preds = {}
    conflicts = set()
    nbrs = {pid: set() for pid in pids}
    for u, v, sc, n_conf in zip(
        df_feats["u"].to_numpy(),
        df_feats["v"].to_numpy(),
        scores,
        df_feats[conf_col].to_numpy(),
    ):
        pu, pv = pids[u], pids[v]
        preds[(pu, pv)] = float(sc)
        nbrs[pu].add(pv)
        if n_conf >= 1:
            conflicts.add((min(pu, pv), max(pu, pv)))
    return preds, conflicts, nbrs


def run_ablation(
    cfg: dict,
    synthetic: bool = True,
    raw_csv: Path | None = None,
    img_emb: Path | None = None,
    txt_emb: Path | None = None,
) -> pd.DataFrame:
    seed = cfg["seed"]
    if synthetic:
        df, E_img_raw, E_txt_raw = _make_synthetic_dataset(seed=seed)
    else:
        df, E_img_raw, E_txt_raw = _load_real_data(raw_csv, img_emb, txt_emb)

    if "fold" not in df.columns:
        df = make_folds(df, n_splits=cfg["n_folds"], seed=seed)
    attr_df = extract_attributes_df(df)
    attrs = attr_df.to_dict(orient="records")
    E_tfidf, X_word, X_char = encode_tfidf(
        df["title"],
        word_max_features=cfg["stage1"]["tfidf_max_features"],
        char_max_features=cfg["stage1"]["tfidf_max_features"],
        return_components=True,
    )
    phash = df["image_phash"].fillna("").astype(str).tolist()
    folds = df["fold"].to_numpy()
    pids = df["posting_id"].tolist()
    labels_grp = df["label_group"].tolist()

    tr_folds = list(range(cfg["n_folds"] - 2))
    val_fold = cfg["n_folds"] - 2
    test_fold = cfg["n_folds"] - 1

    s2 = cfg["stage2"]
    E_img_qe = alpha_query_expansion(E_img_raw, k=s2["qe_k"], alpha=s2["qe_alpha"], tau_qe=s2["qe_tau"], folds=folds)
    E_txt_qe = alpha_query_expansion(E_txt_raw, k=s2["qe_k"], alpha=s2["qe_alpha"], tau_qe=s2["qe_tau"], folds=folds)
    E_mm_raw = build_multimodal_embeddings(E_img_raw, E_txt_raw)
    E_mm_qe = alpha_query_expansion(
        E_mm_raw, k=s2.get("qe_mm_k", 4), alpha=s2["qe_alpha"], tau_qe=s2.get("qe_mm_tau", 0.70), folds=folds
    )

    cands_raw = generate_candidates(
        E_img_raw, E_txt_raw, E_tfidf, [""] * len(df),
        K_img=30, K_txt=30, K_tfidf=0, max_hamming=-1, folds=folds,
    )
    cands_qe, ctx_qe = generate_candidates_with_context(
        E_img_qe, E_txt_qe, E_tfidf, phash,
        K_img=s2["K_img"], K_txt=s2["K_txt"], K_tfidf=s2["K_tfidf"],
        K_mm=s2.get("K_mm", 50), E_mm=E_mm_qe,
        max_hamming=s2["phash_max_hamming"], folds=folds,
    )

    def _split_pairs(pairs, E_i, E_t, E_ir=None, E_tr=None, E_m=None, ctx=None):
        feats = build_features_df(
            pairs, E_i, E_t, E_tfidf, phash, attrs,
            labels=[int(labels_grp[u] == labels_grp[v]) for u, v in pairs],
            tol=cfg["stage0"]["attr_tol"],
            E_img_raw=E_ir, E_txt_raw=E_tr, E_mm=E_m,
            X_word=X_word, X_char=X_char, retrieval_ctx=ctx,
        )
        u_folds = folds[feats["u"].to_numpy()]
        tr_df = feats[np.isin(u_folds, tr_folds)].reset_index(drop=True)
        va_df = feats[u_folds == val_fold].reset_index(drop=True)
        te_df = feats[u_folds == test_fold].reset_index(drop=True)
        return feats, tr_df, va_df, te_df

    _, _, va_raw, te_raw = _split_pairs(cands_raw, E_img_raw, E_txt_raw)
    all_qe, tr_qe, va_qe, te_qe = _split_pairs(
        cands_qe, E_img_qe, E_txt_qe, E_img_raw, E_txt_raw, E_mm_qe, ctx_qe
    )

    val_df = df[df["fold"] == val_fold]
    test_df = df[df["fold"] == test_fold]
    val_pids, test_pids = val_df["posting_id"].tolist(), test_df["posting_id"].tolist()
    val_true, test_true = build_true_groups(val_df), build_true_groups(test_df)

    results = []

    va_p0, va_c0, _ = _pairs_to_pid_map(va_raw, 0.5 * (va_raw["s_img"] + va_raw["s_txt"]).to_numpy(), pids)
    te_p0, te_c0, te_n0 = _pairs_to_pid_map(te_raw, 0.5 * (te_raw["s_img"] + te_raw["s_txt"]).to_numpy(), pids)
    results.append(_evaluate_config("C0_baseline", va_p0, te_p0, va_c0, te_c0, val_true, test_true, val_pids, test_pids, te_n0, cfg, False, None))

    s_va1 = (0.4 * va_qe["s_img"] + 0.4 * va_qe["s_txt"] + 0.2 * va_qe["s_tfidf"]).to_numpy()
    s_te1 = (0.4 * te_qe["s_img"] + 0.4 * te_qe["s_txt"] + 0.2 * te_qe["s_tfidf"]).to_numpy()
    va_p1, va_c1, _ = _pairs_to_pid_map(va_qe, s_va1, pids)
    te_p1, te_c1, te_n1 = _pairs_to_pid_map(te_qe, s_te1, pids)
    results.append(_evaluate_config("C1_plus_qe_tfidf", va_p1, te_p1, va_c1, te_c1, val_true, test_true, val_pids, test_pids, te_n1, cfg, False, None))

    s3 = cfg["stage3"]
    backend_fast = "lightgbm" if synthetic else s3["gbdt_backend"]
    n_est_eff = min(s3["n_estimators"], 250) if synthetic else s3["n_estimators"]

    pos_c2 = tr_qe[tr_qe["label"] == 1]
    neg_c2 = tr_qe[tr_qe["label"] == 0]
    neg_c2 = neg_c2.sample(n=min(len(neg_c2), len(pos_c2) * s3["neg_pos_ratio"]), random_state=seed)
    tr_c2 = pd.concat([pos_c2, neg_c2], ignore_index=True).sample(frac=1.0, random_state=seed)
    m_c2 = train_iterative_reranker(
        tr_c2, va_qe, FEAT_COLS, backend="lightgbm",
        n_estimators=n_est_eff, learning_rate=s3["learning_rate"],
        num_leaves=s3["num_leaves"], seed=seed, iterative_hard_mining=False,
    )
    va_p2, va_c2, _ = _pairs_to_pid_map(va_qe, m_c2.predict_proba(va_qe[FEAT_COLS])[:, 1], pids)
    te_p2, te_c2, te_n2 = _pairs_to_pid_map(te_qe, m_c2.predict_proba(te_qe[FEAT_COLS])[:, 1], pids)
    results.append(_evaluate_config("C2_plus_rerank_attrs", va_p2, te_p2, va_c2, te_c2, val_true, test_true, val_pids, test_pids, te_n2, cfg, False, None))

    u_all_folds = folds[all_qe["u"].to_numpy()]
    p_s3_all = np.zeros(len(all_qe), dtype=np.float32)
    va_mask_all = (u_all_folds == val_fold)
    te_mask_all = (u_all_folds == test_fold)
    va_logits = np.zeros(int(va_mask_all.sum()), dtype=np.float64)
    te_logits = np.zeros(int(te_mask_all.sum()), dtype=np.float64)

    for oof_f in tr_folds:
        in_folds = [x for x in tr_folds if x != oof_f]
        tr_sub = all_qe[np.isin(u_all_folds, in_folds)]
        oof_sub = all_qe[u_all_folds == oof_f]
        tr_s = sample_aa_hnm(
            tr_sub, lam=s3["aa_hnm_lambda"], neg_pos_ratio=s3["neg_pos_ratio"],
            beta=s3["conflict_weight_beta"], seed=seed + oof_f,
        )
        tr_s = apply_modality_dropout(
            tr_s, p_drop_img=s3["p_drop_img"], p_drop_txt=s3["p_drop_txt"],
            seed=seed + oof_f, mode=s3.get("dropout_mode", "augment"),
        )
        m_fold = train_iterative_reranker(
            tr_s, oof_sub, FEAT_COLS, backend=backend_fast,
            n_estimators=n_est_eff, learning_rate=s3["learning_rate"],
            num_leaves=s3["num_leaves"], seed=seed + oof_f, iterative_hard_mining=False,
        )
        p_s3_all[u_all_folds == oof_f] = m_fold.predict_proba(oof_sub[FEAT_COLS])[:, 1].astype(np.float32)
        va_logits += _logit(m_fold.predict_proba(va_qe[FEAT_COLS])[:, 1]) / len(tr_folds)
        te_logits += _logit(m_fold.predict_proba(te_qe[FEAT_COLS])[:, 1]) / len(tr_folds)

    p_va_s3 = _sigmoid(va_logits).astype(np.float32)
    p_te_s3 = _sigmoid(te_logits).astype(np.float32)
    p_s3_all[va_mask_all] = p_va_s3
    p_s3_all[te_mask_all] = p_te_s3

    va_p3, va_c3, _ = _pairs_to_pid_map(va_qe, p_va_s3, pids)
    te_p3, te_c3, te_n3 = _pairs_to_pid_map(te_qe, p_te_s3, pids)
    results.append(_evaluate_config("C3_plus_aahnm_dropout", va_p3, te_p3, va_c3, te_c3, val_true, test_true, val_pids, test_pids, te_n3, cfg, False, None))

    if s3.get("use_graph_meta", True):
        meta_all = build_graph_meta_features(all_qe, p_s3_all, n_nodes=len(df))
        act_mask = active_meta_mask(meta_all)
        tr_meta_mask = np.isin(u_all_folds, tr_folds) & act_mask
        va_meta_mask = va_mask_all & act_mask
        y_all_np = all_qe["label"].to_numpy()
        if int(y_all_np[tr_meta_mask].sum()) >= 10 and int((y_all_np[tr_meta_mask] == 0).sum()) >= 10:
            meta_model = train_graph_meta_stacker(
                meta_all.loc[tr_meta_mask], y_all_np[tr_meta_mask],
                meta_all.loc[va_meta_mask] if va_meta_mask.any() else None,
                y_all_np[va_meta_mask] if va_meta_mask.any() else None,
                seed=seed, use_ensemble=(not synthetic),
            )
            p_va_c4 = predict_graph_meta(meta_model, meta_all.loc[va_mask_all].reset_index(drop=True))
            p_te_c4 = predict_graph_meta(meta_model, meta_all.loc[te_mask_all].reset_index(drop=True))
        else:
            p_va_c4, p_te_c4 = p_va_s3, p_te_s3
    else:
        p_va_c4, p_te_c4 = p_va_s3, p_te_s3

    va_p4, va_c4, _ = _pairs_to_pid_map(va_qe, p_va_c4, pids)
    te_p4, te_c4, te_n4 = _pairs_to_pid_map(te_qe, p_te_c4, pids)
    results.append(_evaluate_config(
        "C4_full_pipeline", va_p4, te_p4, va_c4, te_c4,
        val_true, test_true, val_pids, test_pids, te_n4,
        cfg, True, cfg["stage4"]["tau_soft"], use_correlation_cluster=True,
    ))

    res_df = pd.DataFrame(results)[["config", "precision", "recall", "pair_f1", "rowwise_f1", "recall_at_k", "best_tau"]]
    return res_df


def main():
    parser = argparse.ArgumentParser(description="Run 5-config ablation for ProductMatch.")
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    parser.add_argument("--synthetic", action="store_true", help="Run on synthetic multimodal benchmark data.")
    parser.add_argument("--raw-csv", type=Path, default=None)
    parser.add_argument("--img-emb", type=Path, default=None)
    parser.add_argument("--txt-emb", type=Path, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    use_synthetic = args.synthetic or args.raw_csv is None
    if not use_synthetic and (args.img_emb is None or args.txt_emb is None):
        raise ValueError("Provide --img-emb and --txt-emb when using --raw-csv.")

    res_df = run_ablation(cfg, synthetic=use_synthetic, raw_csv=args.raw_csv, img_emb=args.img_emb, txt_emb=args.txt_emb)
    print(res_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
