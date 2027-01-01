import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.stage0_data.attr_extractor import compare_product_type, has_near_miss_code
from src.stage2_retrieval.candidate_gen import build_multimodal_embeddings, hamming_distance

_BYTE_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

NUMERIC_ATTR_KEYS = ("storage", "weight", "volume", "length", "pack")

FEAT_COLS_LEGACY = [
    "s_img", "s_txt", "s_tfidf", "phash_dist", "s_prod", "s_diff",
    "img_gap_u", "img_z_u", "txt_gap_u", "txt_z_u",
    "phi_storage", "phi_weight", "phi_volume", "phi_length", "phi_pack",
    "code_jaccard", "tier_conflict", "code_conflict", "num_match", "num_conflict",
    "is_img_missing", "is_txt_missing",
]

FEAT_COLS = [
    # Direct similarities (raw + QE + multimodal + split TF-IDF + pHash)
    "s_img_raw", "s_txt_raw", "s_mm_raw",
    "s_img", "s_txt", "s_mm",
    "qe_delta_img", "qe_delta_txt",
    "s_tfidf", "s_tfidf_word", "s_tfidf_char",
    "phash_dist", "phash_exact",
    # Multimodal interactions
    "s_prod", "s_prod_raw", "s_diff", "s_min", "s_max", "s_harm",
    # Two-sided neighborhood stats (u and v)
    "img_gap_u", "img_gap_v", "img_z_u", "img_z_v",
    "txt_gap_u", "txt_gap_v", "txt_z_u", "txt_z_v",
    "mm_gap_u", "mm_gap_v", "mm_z_u", "mm_z_v",
    "tfidf_gap_u", "tfidf_gap_v", "tfidf_z_u", "tfidf_z_v",
    # CSLS anti-hubness & local density
    "csls5_img", "csls15_img", "csls5_txt", "csls15_txt",
    "csls5_mm", "csls15_mm", "csls5_tfidf", "r5_mm_mean",
    # Reciprocal ranks & mutual flags
    "rk_img_mean", "rk_img_max", "rk_txt_mean", "rk_txt_max",
    "rk_mm_min", "rk_mm_max", "rk_tf_mean",
    "is_mutual_top1_mm", "is_mutual_cand",
    # 2nd-order shared-neighbor (mini-GNN) features
    "nbr2_img", "nbr2_txt", "nbr2_mm", "nbr2_tf",
    # Lexical surface, containment & standalone numbers
    "tok_jacc", "tok_cont", "first_tok_overlap", "len_min", "len_ratio",
    "num_tok_jacc", "num_tok_conflict", "num_tok_shared",
    # High-precision V2/V4 tri-state attributes + product_type
    "phi_storage", "phi_weight", "phi_volume", "phi_length", "phi_pack",
    "phi_type", "type_conflict",
    "tier_match", "tier_conflict",
    "code_jaccard", "code_conflict", "near_miss_code",
    "num_match", "num_hard_conflict", "num_conflict",
    # Modality flags
    "is_img_missing", "is_txt_missing",
]

# Chặng 4 extended schema (used by kaggle/train_v6_identity_84k.py; keeps FEAT_COLS intact for v3/v5)
FEAT_COLS_V6 = FEAT_COLS + [
    "phi_brand", "brand_conflict",
    "phi_ram", "ram_conflict",
    "phi_battery", "battery_conflict",
    "phi_units_per_pack", "units_per_pack_conflict",
    "phi_pack_count", "pack_count_conflict",
    "phi_variant", "variant_conflict",
    "phi_network", "network_conflict",
    "identity_sufficient",
]


def _to_float_set(val) -> set[float]:
    if val is None:
        return set()
    if isinstance(val, (set, list, tuple, np.ndarray)):
        out = set()
        for x in val:
            if x is not None and not pd.isna(x):
                out.add(float(x))
        return out
    if pd.isna(val):
        return set()
    return {float(val)}


def compare_numeric_attr(val_u, val_v, tol: float = 0.02) -> int:
    """Tri-state comparison supporting either scalar values or iterables/sets of values."""
    su = _to_float_set(val_u)
    sv = _to_float_set(val_v)
    if not su or not sv:
        return 0
    for vu in su:
        for vv in sv:
            if abs(vu - vv) / max(vu, vv, 1e-9) <= tol:
                return 1
    return -1


def jaccard(a, b) -> float:
    sa, sb = set(a or ()), set(b or ())
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _dense_pair_dot(E: np.ndarray, u: np.ndarray, v: np.ndarray, chunk: int = 250_000) -> np.ndarray:
    out = np.empty(len(u), dtype=np.float32)
    for s in range(0, len(u), chunk):
        e = min(s + chunk, len(u))
        out[s:e] = np.einsum("ij,ij->i", E[u[s:e]], E[v[s:e]])
    return out


def _sparse_pair_dot(mat: csr_matrix, u: np.ndarray, v: np.ndarray, chunk: int = 300_000) -> np.ndarray:
    out = np.empty(len(u), dtype=np.float32)
    for s in range(0, len(u), chunk):
        e = min(s + chunk, len(u))
        out[s:e] = np.asarray(mat[u[s:e]].multiply(mat[v[s:e]]).sum(axis=1)).ravel()
    return out


def compute_nbr_stats(pairs: list[tuple[int, int]], E_img: np.ndarray, E_txt: np.ndarray) -> dict[str, dict[int, float]]:
    if not pairs:
        return {k: {} for k in ("img_max", "img_mean", "img_std", "txt_max", "txt_mean", "txt_std")}
    u_arr = np.fromiter((p[0] for p in pairs), dtype=np.int64, count=len(pairs))
    v_arr = np.fromiter((p[1] for p in pairs), dtype=np.int64, count=len(pairs))
    s_img = _dense_pair_dot(E_img, u_arr, v_arr)
    s_txt = _dense_pair_dot(E_txt, u_arr, v_arr)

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


def _extract_attr_sets(attrs: list[dict]) -> list[dict]:
    parsed = []
    for a in attrs:
        pt = a.get("product_type")
        d = {
            "tiers": set(a.get("tiers") or ()),
            "model_codes": set(a.get("model_codes") or ()),
            "numbers": set(a.get("numbers") or ()),
            "tokens": set(a.get("tokens") or ()),
            "first_tokens": set(a.get("first_tokens") or ()),
            "title_len": int(a.get("title_len") or len(a.get("tokens") or ())),
            "product_type": pt if (isinstance(pt, str) and pt) else None,
        }
        for k in NUMERIC_ATTR_KEYS:
            vals_key = f"{k}_vals"
            all_key = f"{k}_all"
            if vals_key in a and a[vals_key] is not None and len(a[vals_key]) > 0:
                d[k] = _to_float_set(a[vals_key])
            elif all_key in a and a[all_key] is not None and len(a[all_key]) > 0:
                d[k] = _to_float_set(a[all_key])
            else:
                d[k] = _to_float_set(a.get(k))
        parsed.append(d)
    return parsed


def build_features_df(
    pairs: list[tuple[int, int]],
    E_img: np.ndarray,
    E_txt: np.ndarray,
    E_tfidf: csr_matrix,
    phash: list[str],
    attrs: list[dict],
    labels: np.ndarray | list[int] | None = None,
    tol: float = 0.02,
    E_img_raw: np.ndarray | None = None,
    E_txt_raw: np.ndarray | None = None,
    E_mm: np.ndarray | None = None,
    X_word: csr_matrix | None = None,
    X_char: csr_matrix | None = None,
    retrieval_ctx: dict | None = None,
) -> pd.DataFrame:
    """Vectorized Stage 3 feature engineering (81 float32 features)."""
    M = len(pairs)
    N = len(E_img)
    if M == 0:
        cols = ["u", "v", *FEAT_COLS] + (["label"] if labels is not None else [])
        return pd.DataFrame(columns=cols)

    u_arr = np.fromiter((p[0] for p in pairs), dtype=np.int32, count=M)
    v_arr = np.fromiter((p[1] for p in pairs), dtype=np.int32, count=M)

    E_img_f = np.asarray(E_img, dtype=np.float32)
    E_txt_f = np.asarray(E_txt, dtype=np.float32)
    E_img_r = np.asarray(E_img_raw, dtype=np.float32) if E_img_raw is not None else E_img_f
    E_txt_r = np.asarray(E_txt_raw, dtype=np.float32) if E_txt_raw is not None else E_txt_f
    E_mm_f = build_multimodal_embeddings(E_img_f, E_txt_f) if E_mm is None else np.asarray(E_mm, dtype=np.float32)

    s_img = _dense_pair_dot(E_img_f, u_arr, v_arr)
    s_txt = _dense_pair_dot(E_txt_f, u_arr, v_arr)
    s_img_raw = _dense_pair_dot(E_img_r, u_arr, v_arr) if E_img_raw is not None else s_img.copy()
    s_txt_raw = _dense_pair_dot(E_txt_r, u_arr, v_arr) if E_txt_raw is not None else s_txt.copy()
    s_mm = _dense_pair_dot(E_mm_f, u_arr, v_arr)
    s_mm_raw = (0.5 * (s_img_raw + s_txt_raw)).astype(np.float32)

    s_tfidf = _sparse_pair_dot(E_tfidf, u_arr, v_arr)
    s_tfidf_word = _sparse_pair_dot(X_word, u_arr, v_arr) if X_word is not None else s_tfidf.copy()
    s_tfidf_char = _sparse_pair_dot(X_char, u_arr, v_arr) if X_char is not None else s_tfidf.copy()

    hashes = np.array([int(h, 16) if h else 0 for h in phash], dtype=np.uint64)
    valid_h = np.array([bool(h) for h in phash], dtype=bool)
    xor_v = hashes[u_arr] ^ hashes[v_arr]
    h_dist = _BYTE_POPCOUNT[xor_v.view(np.uint8).reshape(-1, 8)].sum(axis=1).astype(np.float32)
    h_dist[~(valid_h[u_arr] & valid_h[v_arr])] = 64.0
    phash_exact = (h_dist == 0).astype(np.float32)

    tmp = pd.DataFrame({"u": u_arr, "s_img": s_img, "s_txt": s_txt, "s_mm": s_mm, "s_tfidf": s_tfidf})
    g_u = tmp.groupby("u")
    stats_max = {c: np.nan_to_num(g_u[c].max().reindex(range(N)).to_numpy(dtype=np.float32), nan=0.0) for c in ("s_img", "s_txt", "s_mm", "s_tfidf")}
    stats_mean = {c: np.nan_to_num(g_u[c].mean().reindex(range(N)).to_numpy(dtype=np.float32), nan=0.0) for c in ("s_img", "s_txt", "s_mm", "s_tfidf")}
    stats_std = {c: np.nan_to_num(g_u[c].std(ddof=0).fillna(0.0).reindex(range(N)).to_numpy(dtype=np.float32), nan=0.0) for c in ("s_img", "s_txt", "s_mm", "s_tfidf")}

    if retrieval_ctx is not None:
        r5_img, r15_img = retrieval_ctx["r5_img"], retrieval_ctx["r15_img"]
        r5_txt, r15_txt = retrieval_ctx["r5_txt"], retrieval_ctx["r15_txt"]
        r5_mm, r15_mm = retrieval_ctx["r5_mm"], retrieval_ctx["r15_mm"]
        r5_tf = retrieval_ctx["r5_tf"]

        rk_img_u = np.fromiter((retrieval_ctx["rank_img"][u].get(v, 99) for u, v in pairs), dtype=np.float32, count=M)
        rk_img_v = np.fromiter((retrieval_ctx["rank_img"][v].get(u, 99) for u, v in pairs), dtype=np.float32, count=M)
        rk_txt_u = np.fromiter((retrieval_ctx["rank_txt"][u].get(v, 99) for u, v in pairs), dtype=np.float32, count=M)
        rk_txt_v = np.fromiter((retrieval_ctx["rank_txt"][v].get(u, 99) for u, v in pairs), dtype=np.float32, count=M)
        rk_mm_u = np.fromiter((retrieval_ctx["rank_mm"][u].get(v, 99) for u, v in pairs), dtype=np.float32, count=M)
        rk_mm_v = np.fromiter((retrieval_ctx["rank_mm"][v].get(u, 99) for u, v in pairs), dtype=np.float32, count=M)
        rk_tf_u = np.fromiter((retrieval_ctx["rank_tf"][u].get(v, 99) for u, v in pairs), dtype=np.float32, count=M)
        rk_tf_v = np.fromiter((retrieval_ctx["rank_tf"][v].get(u, 99) for u, v in pairs), dtype=np.float32, count=M)
        is_mutual_cand = np.fromiter((1.0 if u in retrieval_ctx["cand_sets"][v] else 0.0 for u, v in pairs), dtype=np.float32, count=M)

        nbr2_img = _sparse_pair_dot(retrieval_ctx["A_img"], u_arr, v_arr)
        nbr2_txt = _sparse_pair_dot(retrieval_ctx["A_txt"], u_arr, v_arr)
        nbr2_mm = _sparse_pair_dot(retrieval_ctx["A_mm"], u_arr, v_arr)
        nbr2_tf = _sparse_pair_dot(retrieval_ctx["A_tf"], u_arr, v_arr)
    else:
        r5_img = r15_img = stats_mean["s_img"]
        r5_txt = r15_txt = stats_mean["s_txt"]
        r5_mm = r15_mm = stats_mean["s_mm"]
        r5_tf = stats_mean["s_tfidf"]
        pair_set = set(pairs)
        is_mutual_cand = np.fromiter((1.0 if (v, u) in pair_set else 0.0 for u, v in pairs), dtype=np.float32, count=M)
        rk_img_u = rk_img_v = rk_txt_u = rk_txt_v = rk_mm_u = rk_mm_v = rk_tf_u = rk_tf_v = np.full(M, 10.0, dtype=np.float32)
        nbr2_img = nbr2_txt = nbr2_mm = nbr2_tf = np.zeros(M, dtype=np.float32)

    parsed = _extract_attr_sets(attrs)
    phi_storage = np.empty(M, dtype=np.float32)
    phi_weight = np.empty(M, dtype=np.float32)
    phi_volume = np.empty(M, dtype=np.float32)
    phi_length = np.empty(M, dtype=np.float32)
    phi_pack = np.empty(M, dtype=np.float32)
    phi_type = np.empty(M, dtype=np.float32)
    type_conf = np.empty(M, dtype=np.float32)
    tier_match = np.empty(M, dtype=np.float32)
    tier_conf = np.empty(M, dtype=np.float32)
    code_jacc = np.empty(M, dtype=np.float32)
    code_conf = np.empty(M, dtype=np.float32)
    near_miss = np.empty(M, dtype=np.float32)
    tok_jacc = np.empty(M, dtype=np.float32)
    tok_cont = np.empty(M, dtype=np.float32)
    first_tok_ov = np.empty(M, dtype=np.float32)
    len_min = np.empty(M, dtype=np.float32)
    len_ratio = np.empty(M, dtype=np.float32)
    num_tok_jacc = np.empty(M, dtype=np.float32)
    num_tok_conf = np.empty(M, dtype=np.float32)
    num_tok_sh = np.empty(M, dtype=np.float32)

    from src.stage0_data.attr_extractor import compare_str_sets, is_identity_sufficient

    phi_brand = np.zeros(M, dtype=np.float32)
    phi_ram = np.zeros(M, dtype=np.float32)
    phi_bat = np.zeros(M, dtype=np.float32)
    phi_units = np.zeros(M, dtype=np.float32)
    phi_pcount = np.zeros(M, dtype=np.float32)
    phi_var = np.zeros(M, dtype=np.float32)
    phi_net = np.zeros(M, dtype=np.float32)
    ident_ok_arr = np.ones(M, dtype=np.float32)

    for i, (u, v) in enumerate(pairs):
        au, av = parsed[u], parsed[v]
        raw_u, raw_v = attrs[u], attrs[v]
        phi_brand[i] = float(compare_str_sets(raw_u.get("brands"), raw_v.get("brands")))
        phi_ram[i] = float(compare_numeric_attr(raw_u.get("ram_all"), raw_v.get("ram_all"), tol=tol))
        phi_bat[i] = float(compare_numeric_attr(raw_u.get("battery_mah_all"), raw_v.get("battery_mah_all"), tol=tol))
        phi_units[i] = float(compare_numeric_attr(raw_u.get("units_per_pack_all"), raw_v.get("units_per_pack_all"), tol=0.0))
        phi_pcount[i] = float(compare_numeric_attr(raw_u.get("pack_count_all"), raw_v.get("pack_count_all"), tol=0.0))
        vu, vv = set(raw_u.get("variant_tiers") or ()), set(raw_v.get("variant_tiers") or ())
        phi_var[i] = 0.0 if (not vu or not vv) else (1.0 if vu == vv else -1.0)
        nu_, nv_ = set(raw_u.get("network_tiers") or ()), set(raw_v.get("network_tiers") or ())
        phi_net[i] = 0.0 if (not nu_ or not nv_) else (1.0 if (nu_ & nv_) else -1.0)
        ident_ok_arr[i] = float(is_identity_sufficient(raw_u, has_img=True, has_txt=True))

        phi_storage[i] = compare_numeric_attr(au["storage"], av["storage"], tol=tol)
        phi_weight[i] = compare_numeric_attr(au["weight"], av["weight"], tol=tol)
        phi_volume[i] = compare_numeric_attr(au["volume"], av["volume"], tol=tol)
        phi_length[i] = compare_numeric_attr(au["length"], av["length"], tol=tol)
        phi_pack[i] = compare_numeric_attr(au["pack"], av["pack"], tol=tol)
        pt_cmp = compare_product_type(au["product_type"], av["product_type"])
        phi_type[i] = float(pt_cmp)
        type_conf[i] = 1.0 if pt_cmp == -1 else 0.0

        tu, tv = au["tiers"], av["tiers"]
        tier_match[i] = 1.0 if (tu and tv and (tu & tv)) else 0.0
        tier_conf[i] = 1.0 if (tu and tv and tu != tv) else 0.0

        cu, cv = au["model_codes"], av["model_codes"]
        if cu and cv:
            inter = len(cu & cv)
            code_jacc[i] = inter / len(cu | cv)
            code_conf[i] = 1.0 if inter == 0 else 0.0
            near_miss[i] = float(has_near_miss_code(cu, cv)) if inter == 0 else 0.0
        else:
            code_jacc[i] = 0.0
            code_conf[i] = 0.0
            near_miss[i] = 0.0

        tku, tkv = au["tokens"], av["tokens"]
        if tku and tkv:
            inter = len(tku & tkv)
            tok_jacc[i] = inter / len(tku | tkv)
            tok_cont[i] = inter / min(len(tku), len(tkv))
        else:
            tok_jacc[i] = 0.0
            tok_cont[i] = 0.0

        fu, fv = au["first_tokens"], av["first_tokens"]
        first_tok_ov[i] = (len(fu & fv) / min(len(fu), len(fv))) if (fu and fv) else 0.0

        lu_, lv_ = au["title_len"], av["title_len"]
        len_min[i] = float(min(lu_, lv_))
        len_ratio[i] = float(min(lu_, lv_)) / float(max(lu_, lv_, 1))

        nu, nv = au["numbers"], av["numbers"]
        if nu and nv:
            inter = len(nu & nv)
            num_tok_jacc[i] = inter / len(nu | nv)
            num_tok_conf[i] = 1.0 if inter == 0 else 0.0
            num_tok_sh[i] = float(inter)
        else:
            num_tok_jacc[i] = 0.0
            num_tok_conf[i] = 0.0
            num_tok_sh[i] = 0.0

    num_match = (
        (phi_storage == 1).astype(np.float32) + (phi_weight == 1).astype(np.float32)
        + (phi_volume == 1).astype(np.float32) + (phi_length == 1).astype(np.float32)
        + (phi_pack == 1).astype(np.float32) + (phi_type == 1).astype(np.float32)
        + tier_match + (code_jacc > 0).astype(np.float32)
    )
    num_hard_conflict = (
        (phi_storage == -1).astype(np.float32) + (phi_weight == -1).astype(np.float32)
        + (phi_volume == -1).astype(np.float32) + (phi_length == -1).astype(np.float32)
        + (phi_pack == -1).astype(np.float32) + tier_conf
    )
    num_conflict = num_hard_conflict + code_conf

    pos_i = np.maximum(s_img, 0.0)
    pos_t = np.maximum(s_txt, 0.0)

    df = pd.DataFrame({
        "u": u_arr, "v": v_arr,
        "s_img_raw": s_img_raw, "s_txt_raw": s_txt_raw, "s_mm_raw": s_mm_raw,
        "s_img": s_img, "s_txt": s_txt, "s_mm": s_mm,
        "qe_delta_img": (s_img - s_img_raw).astype(np.float32),
        "qe_delta_txt": (s_txt - s_txt_raw).astype(np.float32),
        "s_tfidf": s_tfidf, "s_tfidf_word": s_tfidf_word, "s_tfidf_char": s_tfidf_char,
        "phash_dist": h_dist, "phash_exact": phash_exact,
        "s_prod": (s_img * s_txt).astype(np.float32),
        "s_prod_raw": (s_img_raw * s_txt_raw).astype(np.float32),
        "s_diff": np.abs(s_img - s_txt).astype(np.float32),
        "s_min": np.minimum(s_img, s_txt).astype(np.float32),
        "s_max": np.maximum(s_img, s_txt).astype(np.float32),
        "s_harm": ((2.0 * pos_i * pos_t) / (pos_i + pos_t + 1e-6)).astype(np.float32),
        "img_gap_u": (stats_max["s_img"][u_arr] - s_img).astype(np.float32),
        "img_gap_v": (stats_max["s_img"][v_arr] - s_img).astype(np.float32),
        "img_z_u": ((s_img - stats_mean["s_img"][u_arr]) / (stats_std["s_img"][u_arr] + 1e-6)).astype(np.float32),
        "img_z_v": ((s_img - stats_mean["s_img"][v_arr]) / (stats_std["s_img"][v_arr] + 1e-6)).astype(np.float32),
        "txt_gap_u": (stats_max["s_txt"][u_arr] - s_txt).astype(np.float32),
        "txt_gap_v": (stats_max["s_txt"][v_arr] - s_txt).astype(np.float32),
        "txt_z_u": ((s_txt - stats_mean["s_txt"][u_arr]) / (stats_std["s_txt"][u_arr] + 1e-6)).astype(np.float32),
        "txt_z_v": ((s_txt - stats_mean["s_txt"][v_arr]) / (stats_std["s_txt"][v_arr] + 1e-6)).astype(np.float32),
        "mm_gap_u": (stats_max["s_mm"][u_arr] - s_mm).astype(np.float32),
        "mm_gap_v": (stats_max["s_mm"][v_arr] - s_mm).astype(np.float32),
        "mm_z_u": ((s_mm - stats_mean["s_mm"][u_arr]) / (stats_std["s_mm"][u_arr] + 1e-6)).astype(np.float32),
        "mm_z_v": ((s_mm - stats_mean["s_mm"][v_arr]) / (stats_std["s_mm"][v_arr] + 1e-6)).astype(np.float32),
        "tfidf_gap_u": (stats_max["s_tfidf"][u_arr] - s_tfidf).astype(np.float32),
        "tfidf_gap_v": (stats_max["s_tfidf"][v_arr] - s_tfidf).astype(np.float32),
        "tfidf_z_u": ((s_tfidf - stats_mean["s_tfidf"][u_arr]) / (stats_std["s_tfidf"][u_arr] + 1e-6)).astype(np.float32),
        "tfidf_z_v": ((s_tfidf - stats_mean["s_tfidf"][v_arr]) / (stats_std["s_tfidf"][v_arr] + 1e-6)).astype(np.float32),
        "csls5_img": (2.0 * s_img - r5_img[u_arr] - r5_img[v_arr]).astype(np.float32),
        "csls15_img": (2.0 * s_img - r15_img[u_arr] - r15_img[v_arr]).astype(np.float32),
        "csls5_txt": (2.0 * s_txt - r5_txt[u_arr] - r5_txt[v_arr]).astype(np.float32),
        "csls15_txt": (2.0 * s_txt - r15_txt[u_arr] - r15_txt[v_arr]).astype(np.float32),
        "csls5_mm": (2.0 * s_mm - r5_mm[u_arr] - r5_mm[v_arr]).astype(np.float32),
        "csls15_mm": (2.0 * s_mm - r15_mm[u_arr] - r15_mm[v_arr]).astype(np.float32),
        "csls5_tfidf": (2.0 * s_tfidf - r5_tf[u_arr] - r5_tf[v_arr]).astype(np.float32),
        "r5_mm_mean": (0.5 * (r5_mm[u_arr] + r5_mm[v_arr])).astype(np.float32),
        "rk_img_mean": (0.5 * (rk_img_u + rk_img_v)).astype(np.float32),
        "rk_img_max": np.maximum(rk_img_u, rk_img_v).astype(np.float32),
        "rk_txt_mean": (0.5 * (rk_txt_u + rk_txt_v)).astype(np.float32),
        "rk_txt_max": np.maximum(rk_txt_u, rk_txt_v).astype(np.float32),
        "rk_mm_min": np.minimum(rk_mm_u, rk_mm_v).astype(np.float32),
        "rk_mm_max": np.maximum(rk_mm_u, rk_mm_v).astype(np.float32),
        "rk_tf_mean": (0.5 * (rk_tf_u + rk_tf_v)).astype(np.float32),
        "is_mutual_top1_mm": ((rk_mm_u == 1) & (rk_mm_v == 1)).astype(np.float32),
        "is_mutual_cand": is_mutual_cand,
        "nbr2_img": nbr2_img, "nbr2_txt": nbr2_txt, "nbr2_mm": nbr2_mm, "nbr2_tf": nbr2_tf,
        "tok_jacc": tok_jacc, "tok_cont": tok_cont, "first_tok_overlap": first_tok_ov,
        "len_min": len_min, "len_ratio": len_ratio,
        "num_tok_jacc": num_tok_jacc, "num_tok_conflict": num_tok_conf, "num_tok_shared": num_tok_sh,
        "phi_storage": phi_storage, "phi_weight": phi_weight, "phi_volume": phi_volume,
        "phi_length": phi_length, "phi_pack": phi_pack,
        "phi_type": phi_type, "type_conflict": type_conf,
        "tier_match": tier_match, "tier_conflict": tier_conf,
        "code_jaccard": code_jacc, "code_conflict": code_conf, "near_miss_code": near_miss,
        "num_match": num_match, "num_hard_conflict": num_hard_conflict, "num_conflict": num_conflict,
        "phi_brand": phi_brand, "brand_conflict": (phi_brand == -1).astype(np.float32),
        "phi_ram": phi_ram, "ram_conflict": (phi_ram == -1).astype(np.float32),
        "phi_battery": phi_bat, "battery_conflict": (phi_bat == -1).astype(np.float32),
        "phi_units_per_pack": phi_units, "units_per_pack_conflict": (phi_units == -1).astype(np.float32),
        "phi_pack_count": phi_pcount, "pack_count_conflict": (phi_pcount == -1).astype(np.float32),
        "phi_variant": phi_var, "variant_conflict": (phi_var == -1).astype(np.float32),
        "phi_network": phi_net, "network_conflict": (phi_net == -1).astype(np.float32),
        "identity_sufficient": ident_ok_arr,
        "is_img_missing": np.zeros(M, dtype=np.float32),
        "is_txt_missing": np.zeros(M, dtype=np.float32),
    })
    if labels is not None:
        df["label"] = np.asarray(labels, dtype=np.int8)
    return df
