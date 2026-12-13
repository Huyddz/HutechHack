import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.stage2_retrieval.candidate_gen import hamming_distance

FEAT_COLS = [
    "s_img",
    "s_txt",
    "s_tfidf",
    "phash_dist",
    "s_prod",
    "s_diff",
    "img_gap_u",
    "img_z_u",
    "txt_gap_u",
    "txt_z_u",
    "phi_storage",
    "phi_weight",
    "phi_volume",
    "phi_length",
    "phi_pack",
    "code_jaccard",
    "tier_conflict",
    "code_conflict",
    "num_match",
    "num_conflict",
    "is_img_missing",
    "is_txt_missing",
]

NUMERIC_ATTR_KEYS = ("storage", "weight", "volume", "length", "pack")


def compare_numeric_attr(val_u, val_v, tol: float = 0.02) -> int:
    if val_u is None or val_v is None or pd.isna(val_u) or pd.isna(val_v):
        return 0
    val_u, val_v = float(val_u), float(val_v)
    rel_diff = abs(val_u - val_v) / max(val_u, val_v, 1e-9)
    return 1 if rel_diff <= tol else -1


def jaccard(a, b) -> float:
    sa, sb = set(a or ()), set(b or ())
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def compute_nbr_stats(pairs: list[tuple[int, int]], E_img: np.ndarray, E_txt: np.ndarray) -> dict[str, dict[int, float]]:
    if not pairs:
        return {k: {} for k in ("img_max", "img_mean", "img_std", "txt_max", "txt_mean", "txt_std")}
    u_arr = np.fromiter((p[0] for p in pairs), dtype=np.int64, count=len(pairs))
    v_arr = np.fromiter((p[1] for p in pairs), dtype=np.int64, count=len(pairs))
    s_img = np.einsum("ij,ij->i", E_img[u_arr], E_img[v_arr])
    s_txt = np.einsum("ij,ij->i", E_txt[u_arr], E_txt[v_arr])

    df_tmp = pd.DataFrame({"u": u_arr, "s_img": s_img, "s_txt": s_txt})
    grp = df_tmp.groupby("u")
    return {
        "img_max": grp["s_img"].max().to_dict(),
        "img_mean": grp["s_img"].mean().to_dict(),
        "img_std": grp["s_img"].std(ddof=0).fillna(0.0).to_dict(),
        "txt_max": grp["s_txt"].max().to_dict(),
        "txt_mean": grp["s_txt"].mean().to_dict(),
        "txt_std": grp["s_txt"].std(ddof=0).fillna(0.0).to_dict(),
    }


def build_pair_features(
    u: int,
    v: int,
    E_img: np.ndarray,
    E_txt: np.ndarray,
    E_tfidf: csr_matrix,
    phash: list[str],
    attrs: list[dict],
    nbr_stats: dict[str, dict[int, float]],
    tol: float = 0.02,
) -> dict:
    s_img = float(np.dot(E_img[u], E_img[v]))
    s_txt = float(np.dot(E_txt[u], E_txt[v]))
    s_tfidf = float(E_tfidf[u].multiply(E_tfidf[v]).sum())
    h_dist = hamming_distance(phash[u], phash[v])

    img_gap_u = nbr_stats["img_max"].get(u, s_img) - s_img
    img_z_u = (s_img - nbr_stats["img_mean"].get(u, s_img)) / (nbr_stats["img_std"].get(u, 0.0) + 1e-6)
    txt_gap_u = nbr_stats["txt_max"].get(u, s_txt) - s_txt
    txt_z_u = (s_txt - nbr_stats["txt_mean"].get(u, s_txt)) / (nbr_stats["txt_std"].get(u, 0.0) + 1e-6)

    au, av = attrs[u], attrs[v]
    tri_states = [compare_numeric_attr(au.get(k), av.get(k), tol=tol) for k in NUMERIC_ATTR_KEYS]

    tiers_u, tiers_v = set(au.get("tiers") or ()), set(av.get("tiers") or ())
    codes_u, codes_v = set(au.get("model_codes") or ()), set(av.get("model_codes") or ())

    tier_conflict = int(bool(tiers_u) and bool(tiers_v) and tiers_u != tiers_v)
    code_jaccard = jaccard(codes_u, codes_v)
    code_conflict = int(bool(codes_u) and bool(codes_v) and code_jaccard == 0.0)

    num_match = sum(x == 1 for x in tri_states) + int(code_jaccard > 0)
    num_conflict = sum(x == -1 for x in tri_states) + tier_conflict + code_conflict

    return {
        "s_img": s_img,
        "s_txt": s_txt,
        "s_tfidf": s_tfidf,
        "phash_dist": h_dist,
        "s_prod": s_img * s_txt,
        "s_diff": abs(s_img - s_txt),
        "img_gap_u": img_gap_u,
        "img_z_u": img_z_u,
        "txt_gap_u": txt_gap_u,
        "txt_z_u": txt_z_u,
        "phi_storage": tri_states[0],
        "phi_weight": tri_states[1],
        "phi_volume": tri_states[2],
        "phi_length": tri_states[3],
        "phi_pack": tri_states[4],
        "code_jaccard": code_jaccard,
        "tier_conflict": tier_conflict,
        "code_conflict": code_conflict,
        "num_match": num_match,
        "num_conflict": num_conflict,
        "is_img_missing": 0,
        "is_txt_missing": 0,
    }


def build_features_df(
    pairs: list[tuple[int, int]],
    E_img: np.ndarray,
    E_txt: np.ndarray,
    E_tfidf: csr_matrix,
    phash: list[str],
    attrs: list[dict],
    labels: np.ndarray | list[int] | None = None,
    tol: float = 0.02,
) -> pd.DataFrame:
    nbr_stats = compute_nbr_stats(pairs, E_img, E_txt)
    rows = []
    for u, v in pairs:
        feat = build_pair_features(u, v, E_img, E_txt, E_tfidf, phash, attrs, nbr_stats, tol=tol)
        feat["u"] = u
        feat["v"] = v
        rows.append(feat)

    df = pd.DataFrame(rows, columns=["u", "v", *FEAT_COLS])
    if labels is not None:
        df["label"] = np.asarray(labels, dtype=np.int8)
    return df
