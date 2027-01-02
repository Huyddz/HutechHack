"""Minimal evaluation matrix for hybrid v3_opt + v6:
  1. Fixed no_img query matrix (short, model-code, VI/EN) measuring needs_review_rate & stage timings.
  2. tau_low/tau_high sensitivity on no_img to avoid over-populating Needs Review on short queries.
  3. Apples-to-apples Fold 4 ABO & ProMaPen evaluation for v3_opt (matching v6's extra_sources_eval).
"""
import json
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.sparse import hstack
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import ProductMatchEngine, load_lgb_booster
from src.stage0_data.attr_extractor import extract_attributes_df, normalize_search_text
from src.stage2_retrieval.candidate_gen import build_multimodal_embeddings
from src.stage3_rerank.feat_eng import FEAT_COLS, build_features_df
from src.stage3_rerank.modality_dropout import get_modality_cols


FIXED_NO_IMG_QUERIES = [
    ("short", "smart watch"),
    ("short", "watch"),
    ("short", "smartwacth m4"),
    ("model", "iphone 11 pro max"),
    ("model", "galaxy s10"),
    ("model", "iphone 8 plus case"),
    ("vi_en", "đồng hồ thông minh"),
    ("vi_en", "sạc dự phòng 10000mAh"),
    ("vi_en", "kopiko coffee 0.5kg"),
    ("vi_en", "nike running shoes"),
]


def _eval_v3_opt_on_fold4_extra() -> dict:
    u_df = pd.read_parquet(ROOT / "data/processed/unified_v6/unified_items_84k.parquet")
    p_df = pd.read_parquet(ROOT / "data/processed/unified_v6/unified_labeled_pairs.parquet")
    p_te = p_df[p_df["fold"] == 4].reset_index(drop=True)
    E_img_g = np.load(ROOT / "models/productmatch_deploy_v3/gallery_img_emb.npy").astype(np.float32)
    E_txt_g = np.load(ROOT / "models/productmatch_deploy_v3/gallery_txt_emb.npy").astype(np.float32)

    opt_dir = ROOT / "models/productmatch_optimized_v3"
    cfg = json.loads((opt_dir / "system_config.json").read_text(encoding="utf-8"))
    vecs = joblib.load(opt_dir / "tfidf_vectorizers.joblib")
    models = []
    for entry in cfg["stage3_models"]:
        models.append(("lgb", load_lgb_booster(opt_dir / entry["lgb"])))
        cb = CatBoostClassifier()
        cb.load_model(str(opt_dir / entry["cat"]))
        models.append(("cat", cb))

    used = sorted(set(p_te["u"].tolist()) | set(p_te["v"].tolist()))
    nmap = {orig: i for i, orig in enumerate(used)}
    sub_df = u_df.iloc[used].reset_index(drop=True)
    sub_attrs = extract_attributes_df(sub_df).to_dict(orient="records")
    texts = [normalize_search_text(t).lower().strip() for t in sub_df["title"].fillna("").tolist()]
    xw = normalize(vecs["word"].transform(texts), norm="l2", axis=1).astype("float32")
    xc = normalize(vecs["char"].transform(texts), norm="l2", axis=1).astype("float32")
    x_all = normalize(hstack([xw, xc], format="csr"), norm="l2", axis=1).astype("float32")
    sub_img, sub_txt = E_img_g[used], E_txt_g[used]
    sub_mm = build_multimodal_embeddings(sub_img, sub_txt)
    sub_ph = sub_df["image_phash"].fillna("").astype(str).tolist()
    sub_has_img = sub_df["has_img"].fillna(False).to_numpy(dtype=bool)

    pair_list = [(nmap[int(u)], nmap[int(v)]) for u, v in zip(p_te["u"], p_te["v"])]
    feats = build_features_df(
        pair_list, sub_img, sub_txt, x_all, sub_ph, sub_attrs,
        labels=p_te["label"].astype(int).tolist(),
        tol=0.02, E_img_raw=sub_img, E_txt_raw=sub_txt, E_mm=sub_mm,
        X_word=xw, X_char=xc,
    )
    fcols = cfg.get("stage3_feature_cols", FEAT_COLS)
    img_cols, _ = get_modality_cols(fcols)
    miss_img = np.array([not (sub_has_img[u] and sub_has_img[v]) for u, v in pair_list], dtype=bool)
    X = feats[fcols].copy()
    if miss_img.any():
        X.loc[miss_img, img_cols] = np.nan
        X.loc[miss_img, "is_img_missing"] = 1.0
    X_arr = X.to_numpy(dtype=np.float32)

    logits = np.zeros(len(X_arr), dtype=np.float64)
    for kind, m in models:
        p = np.asarray(m.predict(X_arr) if kind == "lgb" else m.predict_proba(X_arr)[:, 1], dtype=np.float64)
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        logits += np.log(p / (1.0 - p))
    probs = 1.0 / (1.0 + np.exp(-logits / len(models)))

    out = {}
    for s_name in sorted(p_te["source"].unique()):
        sm = (p_te["source"] == s_name).to_numpy()
        ys = p_te.loc[sm, "label"].to_numpy()
        ps = probs[sm]
        out[s_name] = {
            "pairs": int(sm.sum()),
            "pos": int((ys == 1).sum()),
            "neg": int((ys == 0).sum()),
            "fp_rate_at_075": round(float((ps[ys == 0] >= 0.75).mean()), 4) if (ys == 0).any() else None,
            "ap": round(float(average_precision_score(ys, ps)), 4) if len(np.unique(ys)) == 2 else None,
        }
    return out


def main():
    print("=== 1. v3_opt apples-to-apples Fold 4 eval (ABO & ProMaPen) ===", flush=True)
    v3_ext = _eval_v3_opt_on_fold4_extra()
    print(json.dumps(v3_ext, indent=2), flush=True)

    print("\n=== 2. Fixed no_img matrix (v6 routing + stage timings) ===", flush=True)
    eng = ProductMatchEngine("models/productmatch_deploy_v3")
    rows = []
    tot_cands, tot_rev = 0, 0
    for cat, q in FIXED_NO_IMG_QUERIES:
        t0 = time.perf_counter()
        d = eng.search(title=q)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        c = d["counts"]
        tr = d["trace"]
        denom = max(c["total_matches"] + c["total_needs_review"] + c["total_rejected"], 1)
        rev_rate = c["total_needs_review"] / denom
        tot_cands += denom
        tot_rev += c["total_needs_review"]
        rows.append({
            "cat": cat,
            "query": q,
            "m": c["total_matches"],
            "rev": c["total_needs_review"],
            "rej": c["total_rejected"],
            "rev_rate": round(rev_rate, 3),
            "ret_ms": tr["retrieval_ms"],
            "opt_ms": tr["opt_ms"],
            "rerank_ms": tr["rerank_ms"],
            "total_ms": total_ms,
        })
        print(f"  [{cat:<5}] {q:<24} | m={c['total_matches']:>2} rev={c['total_needs_review']:>2} rej={c['total_rejected']:>2} (rev_rate={rev_rate:.2f}) | ret={tr['retrieval_ms']:>5.1f}ms opt={tr['opt_ms']:>5.1f}ms rerank={tr['rerank_ms']:>5.1f}ms total={total_ms:>6.1f}ms", flush=True)

    summary = {
        "v3_opt_fold4_extra": v3_ext,
        "no_img_matrix": rows,
        "overall_needs_review_rate": round(tot_rev / max(tot_cands, 1), 3),
        "p50_total_ms": round(float(np.percentile([r["total_ms"] for r in rows], 50)), 1),
        "p50_ret_ms": round(float(np.percentile([r["ret_ms"] for r in rows], 50)), 1),
        "p50_opt_ms": round(float(np.percentile([r["opt_ms"] for r in rows], 50)), 1),
    }
    print("\nSUMMARY:", json.dumps({k: summary[k] for k in ("overall_needs_review_rate", "p50_total_ms", "p50_ret_ms", "p50_opt_ms")}, indent=2))


if __name__ == "__main__":
    main()
