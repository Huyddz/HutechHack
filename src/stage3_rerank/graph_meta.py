from collections import defaultdict
import warnings
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

from src.stage3_rerank.gbdt_trainer import EnsembleReranker, _logit


def _sparse_pair_dot(mat: csr_matrix, u: np.ndarray, v: np.ndarray, chunk: int = 300_000) -> np.ndarray:
    out = np.empty(len(u), dtype=np.float32)
    for s in range(0, len(u), chunk):
        e = min(s + chunk, len(u))
        out[s:e] = np.asarray(mat[u[s:e]].multiply(mat[v[s:e]]).sum(axis=1)).ravel()
    return out


def build_graph_meta_features(
    feats_df: pd.DataFrame,
    p_stage3: np.ndarray,
    n_nodes: int,
) -> pd.DataFrame:
    """Build Stage 3.5 Probability-Graph topology features from Stage 3 pairwise probabilities."""
    u_all = feats_df["u"].to_numpy(dtype=np.int32)
    v_all = feats_df["v"].to_numpy(dtype=np.int32)
    p_uv = np.asarray(p_stage3, dtype=np.float32)
    M = len(feats_df)

    pair_idx_map = {(int(u), int(v)): i for i, (u, v) in enumerate(zip(u_all, v_all))}
    p_vu = np.zeros(M, dtype=np.float32)
    has_rev = np.zeros(M, dtype=np.float32)
    for i, (u, v) in enumerate(zip(u_all, v_all)):
        j = pair_idx_map.get((int(v), int(u)))
        if j is not None:
            p_vu[i] = p_uv[j]
            has_rev[i] = 1.0

    p_mean = (0.5 * (p_uv + p_vu)).astype(np.float32)
    p_geo = np.sqrt(np.maximum(p_uv, 0.0) * np.maximum(p_vu, 0.0)).astype(np.float32)
    p_min = np.minimum(p_uv, p_vu)
    p_max = np.maximum(p_uv, p_vu)
    p_diff = np.abs(p_uv - p_vu)

    l_uv = _logit(p_uv).astype(np.float32)
    l_vu = np.where(has_rev > 0.5, _logit(p_vu), -10.0).astype(np.float32)
    l_mean = (0.5 * (l_uv + l_vu)).astype(np.float32)

    keep = p_mean > 0.02
    P_raw = csr_matrix((p_mean[keep], (u_all[keep], v_all[keep])), shape=(n_nodes, n_nodes), dtype=np.float32)
    P_sym = 0.5 * (P_raw + P_raw.T)
    P_sym_norm = normalize(P_sym, norm="l2", axis=1)

    P_sq = P_sym.copy()
    P_sq.data = P_sq.data ** 2
    P_sq_norm = normalize(P_sq, norm="l2", axis=1)

    keep_hi = p_mean > 0.60
    P_hi_raw = csr_matrix((np.ones(int(keep_hi.sum()), dtype=np.float32), (u_all[keep_hi], v_all[keep_hi])), shape=(n_nodes, n_nodes))
    P_hi = ((P_hi_raw + P_hi_raw.T) > 0).astype(np.float32)
    P_hi_norm = normalize(P_hi, norm="l2", axis=1)

    p_2hop_sum = _sparse_pair_dot(P_sym, u_all, v_all)
    p_2hop_cos = _sparse_pair_dot(P_sym_norm, u_all, v_all)
    p_2hop_sq_cos = _sparse_pair_dot(P_sq_norm, u_all, v_all)
    p_2hop_hi_cnt = _sparse_pair_dot(P_hi, u_all, v_all)
    p_2hop_hi_cos = _sparse_pair_dot(P_hi_norm, u_all, v_all)

    deg_sum = np.asarray(P_sym.sum(axis=1)).ravel().astype(np.float32)
    deg_hi = np.asarray(P_hi.sum(axis=1)).ravel().astype(np.float32)
    P_hi8 = (P_sym > 0.80).astype(np.float32)
    deg_hi8 = np.asarray(P_hi8.sum(axis=1)).ravel().astype(np.float32)

    p_max_node = np.zeros(n_nodes, dtype=np.float32)
    p_2nd_node = np.zeros(n_nodes, dtype=np.float32)
    p_3rd_node = np.zeros(n_nodes, dtype=np.float32)
    p_r3_node = np.zeros(n_nodes, dtype=np.float32)
    p_r5_node = np.zeros(n_nodes, dtype=np.float32)
    p_rank_u = np.full(M, 99.0, dtype=np.float32)
    p_rank_v = np.full(M, 99.0, dtype=np.float32)

    node_edges: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for i, (u, p) in enumerate(zip(u_all, p_mean)):
        node_edges[int(u)].append((float(p), i))

    rank_lookup: list[dict[int, int]] = [{} for _ in range(n_nodes)]
    top12_p: dict[int, list[tuple[int, float]]] = {}
    for u, lst in node_edges.items():
        lst.sort(key=lambda x: -x[0])
        p_max_node[u] = lst[0][0]
        p_2nd_node[u] = lst[1][0] if len(lst) > 1 else 0.0
        p_3rd_node[u] = lst[2][0] if len(lst) > 2 else 0.0
        p_r3_node[u] = float(np.mean([x[0] for x in lst[:3]]))
        p_r5_node[u] = float(np.mean([x[0] for x in lst[:5]]))
        top12_p[u] = [(int(v_all[idx_e]), p) for p, idx_e in lst[:12] if p > 0.10]
        for rk, (_, idx_e) in enumerate(lst, start=1):
            p_rank_u[idx_e] = float(rk)
            rank_lookup[u][int(v_all[idx_e])] = rk

    for i, (u, v) in enumerate(zip(u_all, v_all)):
        p_rank_v[i] = float(rank_lookup[int(v)].get(int(u), 99))

    p_2hop_max = np.zeros(M, dtype=np.float32)
    p_2hop_top2 = np.zeros(M, dtype=np.float32)
    p_nbr_jacc = np.zeros(M, dtype=np.float32)
    for i, (u, v) in enumerate(zip(u_all, v_all)):
        if p_mean[i] < 0.02 and p_2hop_sum[i] < 0.05:
            continue
        nu = top12_p.get(int(u))
        nv = top12_p.get(int(v))
        if not nu or not nv:
            continue
        nv_d = dict(nv)
        bridges = []
        min_s = 0.0
        max_s = sum(p for _, p in nv)
        for w, puw in nu:
            pwv = nv_d.get(w)
            if pwv is not None:
                mn = puw if puw < pwv else pwv
                bridges.append(mn)
                min_s += mn
                max_s += max(puw, pwv) - pwv
            else:
                max_s += puw
        if bridges:
            bridges.sort(reverse=True)
            p_2hop_max[i] = bridges[0]
            p_2hop_top2[i] = bridges[1] if len(bridges) > 1 else 0.0
            p_nbr_jacc[i] = min_s / (max_s + 1e-6)

    anchor_cols = [
        c for c in ("s_img", "s_txt", "s_mm", "s_tfidf", "phash_dist", "num_match", "num_hard_conflict", "type_conflict", "code_conflict")
        if c in feats_df.columns
    ]
    data = {
        "p_uv": p_uv, "p_vu": p_vu, "has_rev": has_rev,
        "l_uv": l_uv, "l_vu": l_vu, "l_mean": l_mean,
        "p_mean": p_mean, "p_geo": p_geo, "p_min": p_min, "p_max": p_max, "p_diff": p_diff,
        "p_rank_min": np.minimum(p_rank_u, p_rank_v),
        "p_rank_max": np.maximum(p_rank_u, p_rank_v),
        "p_rank_mean": (0.5 * (p_rank_u + p_rank_v)).astype(np.float32),
        "p_is_mut_top1": ((p_rank_u == 1) & (p_rank_v == 1)).astype(np.float32),
        "p_gap1_u": (p_max_node[u_all] - p_mean).astype(np.float32),
        "p_gap1_v": (p_max_node[v_all] - p_mean).astype(np.float32),
        "p_gap1_max": np.maximum(p_max_node[u_all] - p_mean, p_max_node[v_all] - p_mean).astype(np.float32),
        "p_gap2_u": (p_2nd_node[u_all] - p_mean).astype(np.float32),
        "p_gap2_v": (p_2nd_node[v_all] - p_mean).astype(np.float32),
        "p_gap3_u": (p_3rd_node[u_all] - p_mean).astype(np.float32),
        "p_gap3_v": (p_3rd_node[v_all] - p_mean).astype(np.float32),
        "p_csls3": (2.0 * p_mean - p_r3_node[u_all] - p_r3_node[v_all]).astype(np.float32),
        "p_csls5": (2.0 * p_mean - p_r5_node[u_all] - p_r5_node[v_all]).astype(np.float32),
        "deg_u": deg_sum[u_all], "deg_v": deg_sum[v_all],
        "deg_min": np.minimum(deg_sum[u_all], deg_sum[v_all]),
        "deg_max": np.maximum(deg_sum[u_all], deg_sum[v_all]),
        "deg_ratio": (np.minimum(deg_sum[u_all], deg_sum[v_all]) / (np.maximum(deg_sum[u_all], deg_sum[v_all]) + 1e-4)).astype(np.float32),
        "deg_hi_min": np.minimum(deg_hi[u_all], deg_hi[v_all]),
        "deg_hi_max": np.maximum(deg_hi[u_all], deg_hi[v_all]),
        "deg_hi8_min": np.minimum(deg_hi8[u_all], deg_hi8[v_all]),
        "p_2hop_sum": p_2hop_sum, "p_2hop_cos": p_2hop_cos, "p_2hop_sq_cos": p_2hop_sq_cos,
        "p_2hop_hi_cnt": p_2hop_hi_cnt, "p_2hop_hi_cos": p_2hop_hi_cos,
        "p_2hop_max": p_2hop_max, "p_2hop_top2": p_2hop_top2, "p_nbr_jacc": p_nbr_jacc,
        "p_2hop_ratio": (p_2hop_sum / (np.sqrt(deg_sum[u_all] * deg_sum[v_all]) + 1e-4)).astype(np.float32),
    }
    for c in anchor_cols:
        data[c] = feats_df[c].to_numpy(dtype=np.float32)
    return pd.DataFrame(data)


def active_meta_mask(meta_df: pd.DataFrame, p_thr: float = 0.005, bridge_thr: float = 0.15) -> np.ndarray:
    """Consistent active-pair filter applied identically to train, val, and test (preserves exact base-rate)."""
    return (meta_df["p_mean"].to_numpy() > p_thr) | (meta_df["p_2hop_max"].to_numpy() > bridge_thr)


def train_graph_meta_stacker(
    meta_tr: pd.DataFrame,
    y_tr: np.ndarray,
    meta_va: pd.DataFrame | None = None,
    y_va: np.ndarray | None = None,
    seed: int = 42,
    use_ensemble: bool = True,
):
    """Train Stage 3.5 Probability-Graph Meta-Stacker on natural active-pair distribution."""
    X_tr = meta_tr.to_numpy(dtype=np.float32)
    has_val = meta_va is not None and y_va is not None and len(meta_va) > 0
    X_va = meta_va.to_numpy(dtype=np.float32) if has_val else None

    models = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            import lightgbm as lgb

            m_lgb = lgb.LGBMClassifier(
                n_estimators=1200 if has_val else 200,
                learning_rate=0.03, num_leaves=31, min_child_samples=80,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
                reg_alpha=2.0, reg_lambda=5.0, random_state=seed, n_jobs=-1, verbose=-1,
            )
            if has_val:
                m_lgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(50, verbose=False)])
            else:
                m_lgb.fit(X_tr, y_tr)
            models.append(m_lgb)
        except ImportError:
            pass

        if use_ensemble:
            try:
                from catboost import CatBoostClassifier

                m_cat = CatBoostClassifier(
                    iterations=1200 if has_val else 220,
                    learning_rate=0.04, depth=6, l2_leaf_reg=6.0,
                    random_seed=seed, thread_count=-1, allow_writing_files=False, verbose=False,
                )
                if has_val:
                    m_cat.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=50, verbose=False)
                else:
                    m_cat.fit(X_tr, y_tr)
                models.append(m_cat)
            except ImportError:
                pass

            try:
                import xgboost as xgb

                m_xgb = xgb.XGBClassifier(
                    n_estimators=1200 if has_val else 200,
                    learning_rate=0.03, max_depth=5, min_child_weight=30,
                    subsample=0.8, colsample_bytree=0.75, reg_alpha=2.0, reg_lambda=5.0,
                    tree_method="hist", eval_metric="logloss",
                    early_stopping_rounds=50 if has_val else None,
                    random_state=seed, n_jobs=-1,
                )
                if has_val:
                    m_xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
                else:
                    m_xgb.fit(X_tr, y_tr)
                models.append(m_xgb)
            except ImportError:
                pass

    if not models:
        from sklearn.ensemble import HistGradientBoostingClassifier

        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.04, max_leaf_nodes=31, random_state=seed)
        m.fit(X_tr, y_tr)
        return m
    return EnsembleReranker(models) if len(models) > 1 else models[0]


def predict_graph_meta(model, meta_df: pd.DataFrame, p_thr: float = 0.005, bridge_thr: float = 0.15) -> np.ndarray:
    """Predict calibrated Stage 3.5 probabilities, returning 0.0 outside the active pair mask."""
    out = np.zeros(len(meta_df), dtype=np.float32)
    mask = active_meta_mask(meta_df, p_thr=p_thr, bridge_thr=bridge_thr)
    if mask.any():
        out[mask] = model.predict_proba(meta_df.loc[mask].to_numpy(dtype=np.float32))[:, 1].astype(np.float32)
    return out
