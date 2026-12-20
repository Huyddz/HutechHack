import argparse
import json
import os
from pathlib import Path

import faiss
import imagehash
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.sparse import hstack
from transformers import AutoTokenizer

from models_def import ShopeeImageNet, ShopeeTextNet, compare_num_sets, get_img_transform, parse_attributes_dict
from src.stage2_retrieval.candidate_gen import build_phash_lookup, sparse_cosine_top_k
from src.stage3_rerank.feat_eng import jaccard
from src.stage4_graph.post_process import graph_post_process


def predict_dataset(
    data_path: str,
    img_dir: str,
    art_dir: str = "models/productmatch_deploy_v3",
    out_path: str = "submission.csv",
    top_k: int = 30,
    tau: float | None = None,
) -> pd.DataFrame:
    """Batch 5-stage inference on an unseen CSV/Parquet dataset -> posting_id,matches."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open(f"{art_dir}/system_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    tau = cfg["best_tau"] if tau is None else tau

    df = pd.read_parquet(data_path) if data_path.endswith(".parquet") else pd.read_csv(data_path)
    df = df.reset_index(drop=True)
    if "posting_id" not in df.columns:
        df["posting_id"] = [f"item_{i}" for i in range(len(df))]
    df["title"] = df.get("title", pd.Series([""] * len(df))).fillna("").astype(str)
    df["image"] = df.get("image", pd.Series([""] * len(df))).fillna("").astype(str)

    n = len(df)
    if n == 0:
        out_df = pd.DataFrame(columns=["posting_id", "matches"])
        out_df.to_csv(out_path, index=False)
        return out_df

    # 1. Encode Text + TF-IDF
    tokenizer = AutoTokenizer.from_pretrained(cfg["txt_model_name"])
    txt_model = ShopeeTextNet(cfg["txt_model_name"], cfg["emb_dim"]).to(device)
    txt_model.load_state_dict(torch.load(f"{art_dir}/txt_model_fold0.pt", map_location=device), strict=False)
    txt_model.eval()

    titles = df["title"].tolist()
    txt_chunks = []
    with torch.inference_mode():
        for i in range(0, n, 128):
            enc = tokenizer(["query: " + t for t in titles[i : i + 128]], truncation=True, max_length=64, padding=True, return_tensors="pt").to(device)
            txt_chunks.append(txt_model.extract(enc["input_ids"], enc["attention_mask"]).cpu().numpy())
    E_txt = np.vstack(txt_chunks).astype(np.float32)

    vecs = joblib.load(f"{art_dir}/tfidf_vectorizers.joblib")
    E_tfidf = hstack([vecs["word"].transform(titles), vecs["char"].transform(titles)]).tocsr()

    # 2. Encode Images (graceful fallback for missing/corrupt images)
    img_tfms = get_img_transform(
        cfg["img_model_name"],
        cfg["img_size"],
        cfg.get("img_norm_mean"),
        cfg.get("img_norm_std"),
    )
    img_model = ShopeeImageNet(cfg["img_model_name"], cfg["emb_dim"]).to(device)
    img_model.load_state_dict(torch.load(f"{art_dir}/img_model_fold0.pt", map_location=device), strict=False)
    img_model.eval()

    E_img = np.zeros((n, cfg["emb_dim"]), dtype=np.float32)
    has_img = np.zeros(n, dtype=bool)
    phashes = df["image_phash"].fillna("").astype(str).tolist() if "image_phash" in df.columns else [""] * n
    need_phash = "image_phash" not in df.columns
    batch_imgs, batch_idx = [], []

    def _flush():
        if not batch_imgs:
            return
        embs = img_model.extract(torch.stack(batch_imgs).to(device)).cpu().numpy().astype(np.float32)
        for idx_p, v in zip(batch_idx, embs):
            E_img[idx_p] = v
        batch_imgs.clear()
        batch_idx.clear()

    with torch.inference_mode():
        for i, fn in enumerate(df["image"].tolist()):
            p = os.path.join(img_dir, fn) if (img_dir and fn) else ""
            if p and os.path.exists(p):
                try:
                    rgb = Image.open(p).convert("RGB")
                    if need_phash:
                        phashes[i] = str(imagehash.phash(rgb))
                    batch_imgs.append(img_tfms(rgb))
                    batch_idx.append(i)
                    has_img[i] = True
                except Exception:
                    pass
            if len(batch_imgs) == 64:
                _flush()
        _flush()

    # 3. Multi-channel Retrieval
    k_eff = min(top_k, n)
    idx_i_index = faiss.IndexFlatIP(cfg["emb_dim"])
    idx_i_index.add(E_img)
    sim_i, idx_i = idx_i_index.search(E_img, k_eff)

    idx_t_index = faiss.IndexFlatIP(cfg["emb_dim"])
    idx_t_index.add(E_txt)
    sim_t, idx_t = idx_t_index.search(E_txt, k_eff)

    _, idx_f = sparse_cosine_top_k(E_tfidf, k_eff)
    phash_buckets = build_phash_lookup(phashes, max_hamming=4)

    attrs = [parse_attributes_dict(t) for t in titles]
    pids = df["posting_id"].astype(str).tolist()
    img_stats = {"max": sim_i[:, 0], "mean": sim_i.mean(axis=1), "std": sim_i.std(axis=1)}
    txt_stats = {"max": sim_t[:, 0], "mean": sim_t.mean(axis=1), "std": sim_t.std(axis=1)}

    # 4. Pairwise Features + LightGBM Rerank
    rows, pair_meta = [], []
    for u in range(n):
        nbrs = set(idx_i[u].tolist()) | set(idx_t[u].tolist()) | set(idx_f[u].tolist()) | phash_buckets[u]
        nbrs.discard(u)
        nbrs.discard(-1)
        u_has_txt = bool(titles[u].strip())
        for v in sorted(nbrs):
            v_has_txt = bool(titles[v].strip())
            both_img = bool(has_img[u] and has_img[v])
            both_txt = u_has_txt and v_has_txt

            s_img = float(np.dot(E_img[u], E_img[v])) if both_img else np.nan
            s_txt = float(np.dot(E_txt[u], E_txt[v])) if both_txt else np.nan
            s_tfidf = float(E_tfidf[u].multiply(E_tfidf[v]).sum()) if both_txt else np.nan
            h_dist = (int(phashes[u], 16) ^ int(phashes[v], 16)).bit_count() if (both_img and phashes[u] and phashes[v]) else np.nan

            au, av = attrs[u], attrs[v]
            tri = [compare_num_sets(au[f"{k}_all"], av[f"{k}_all"]) for k in ("storage", "weight", "volume", "pack")]
            tier_conf = int(bool(au["tiers"]) and bool(av["tiers"]) and au["tiers"] != av["tiers"])
            code_jacc = jaccard(au["model_codes"], av["model_codes"])
            code_conf = int(bool(au["model_codes"]) and bool(av["model_codes"]) and code_jacc == 0.0)
            n_match = sum(x == 1 for x in tri) + int(code_jacc > 0)
            n_conf = sum(x == -1 for x in tri) + tier_conf + code_conf

            rows.append({
                "s_img": s_img, "s_txt": s_txt, "s_tfidf": s_tfidf, "phash_dist": h_dist,
                "s_prod": (s_img * s_txt) if (both_img and both_txt) else np.nan,
                "s_diff": abs(s_img - s_txt) if (both_img and both_txt) else np.nan,
                "img_gap": float(img_stats["max"][u] - s_img) if both_img else np.nan,
                "img_z": float((s_img - img_stats["mean"][u]) / (img_stats["std"][u] + 1e-6)) if both_img else np.nan,
                "txt_gap": float(txt_stats["max"][u] - s_txt) if both_txt else np.nan,
                "txt_z": float((s_txt - txt_stats["mean"][u]) / (txt_stats["std"][u] + 1e-6)) if both_txt else np.nan,
                "phi_storage": tri[0], "phi_weight": tri[1], "phi_volume": tri[2], "phi_pack": tri[3],
                "code_jacc": code_jacc, "tier_conflict": tier_conf, "code_conflict": code_conf,
                "num_match": n_match, "num_conflict": n_conf,
                "is_img_missing": int(not both_img), "is_txt_missing": int(not both_txt),
            })
            pair_meta.append((pids[u], pids[v], n_conf))

    directed_preds, conflicts = {}, set()
    if rows:
        feat_df = pd.DataFrame(rows)[cfg["feature_cols"]]
        reranker = lgb.Booster(model_file=f"{art_dir}/lgb_reranker_best.txt")
        probs = np.asarray(reranker.predict(feat_df))
        cb_path = f"{art_dir}/cb_reranker_best.cbm"
        if os.path.exists(cb_path):
            from catboost import CatBoostClassifier

            cb = CatBoostClassifier()
            cb.load_model(cb_path)
            w_map = cfg.get("ensemble_w_lgb_by_mode", {})
            w_clean = float(w_map.get("clean", 0.6))
            w_no_img = float(w_map.get("no_img", 0.6))
            w_no_txt = float(w_map.get("no_txt", 0.6))
            is_im = feat_df["is_img_missing"].to_numpy() == 1
            is_tx = feat_df["is_txt_missing"].to_numpy() == 1
            w_lgb = np.where(is_im, w_no_img, np.where(is_tx, w_no_txt, w_clean))
            probs = w_lgb * probs + (1.0 - w_lgb) * cb.predict_proba(feat_df)[:, 1]
        for (pu, pv, n_conf), p in zip(pair_meta, probs):
            directed_preds[(pu, pv)] = float(p)
            if n_conf >= 1:
                conflicts.add((min(pu, pv), max(pu, pv)))

    # 5. Graph Post-Processing + Conflict Pruning (+ isolated fallback when configured)
    pred_groups = graph_post_process(directed_preds, conflicts, pids, tau=tau, tau_soft=cfg.get("tau_soft"))
    out_df = pd.DataFrame({
        "posting_id": pids,
        "matches": [" ".join(sorted(pred_groups[pid])) for pid in pids],
    })
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    return out_df


def main():
    parser = argparse.ArgumentParser(description="Batch end-to-end prediction for ProductMatch.")
    parser.add_argument("--data-path", default="data/raw/multimodal-product-matching-challenge/test.csv")
    parser.add_argument("--img-dir", default="data/raw/multimodal-product-matching-challenge/test_images")
    parser.add_argument("--art-dir", default="models/productmatch_deploy_v3")
    parser.add_argument("--out", default="submission.csv")
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--tau", type=float, default=None)
    args = parser.parse_args()
    out_df = predict_dataset(args.data_path, args.img_dir, args.art_dir, args.out, args.top_k, args.tau)
    print(f"Saved {len(out_df)} predictions to {args.out}")


if __name__ == "__main__":
    main()
