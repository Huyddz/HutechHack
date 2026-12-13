import numpy as np


def _dense_top_k(E: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    k_eff = min(k, len(E))
    try:
        import faiss

        index = faiss.IndexFlatIP(E.shape[1])
        index.add(np.ascontiguousarray(E, dtype=np.float32))
        return index.search(np.ascontiguousarray(E, dtype=np.float32), k_eff)
    except ImportError:
        # shortcut: chunked numpy fallback when faiss is not installed locally
        n = len(E)
        sims = np.empty((n, k_eff), dtype=np.float32)
        idxs = np.empty((n, k_eff), dtype=np.int64)
        for start in range(0, n, 1024):
            end = min(start + 1024, n)
            scores = E[start:end] @ E.T
            part = np.argpartition(-scores, k_eff - 1, axis=1)[:, :k_eff]
            row_scores = np.take_along_axis(scores, part, axis=1)
            order = np.argsort(-row_scores, axis=1)
            sims[start:end] = np.take_along_axis(row_scores, order, axis=1)
            idxs[start:end] = np.take_along_axis(part, order, axis=1)
        return sims, idxs


def _expand_block(E: np.ndarray, k: int, alpha: float, tau_qe: float) -> np.ndarray:
    if len(E) == 0:
        return E.copy()
    sims, idxs = _dense_top_k(E, k + 1)
    E_new = np.zeros_like(E, dtype=np.float32)
    for i in range(len(E)):
        weights = np.where(sims[i] > tau_qe, np.maximum(sims[i], 0.0) ** alpha, 0.0)
        self_pos = np.where(idxs[i] == i)[0]
        if len(self_pos) > 0:
            weights[self_pos[0]] = 1.0
        else:
            weights = np.append(weights, 1.0)
            nbr_vecs = np.vstack([E[idxs[i]], E[i : i + 1]])
            vec = (weights[:, None] * nbr_vecs).sum(axis=0)
            E_new[i] = vec / (np.linalg.norm(vec) + 1e-12)
            continue
        vec = (weights[:, None] * E[idxs[i]]).sum(axis=0)
        E_new[i] = vec / (np.linalg.norm(vec) + 1e-12)
    return E_new


def alpha_query_expansion(
    E: np.ndarray,
    k: int = 3,
    alpha: float = 3.0,
    tau_qe: float = 0.75,
    folds: np.ndarray | None = None,
) -> np.ndarray:
    """Apply alpha-Query Expansion on L2-normalized embeddings (per-fold if folds given)."""
    E = np.asarray(E, dtype=np.float32)
    if folds is None:
        return _expand_block(E, k=k, alpha=alpha, tau_qe=tau_qe)

    E_out = np.zeros_like(E, dtype=np.float32)
    folds = np.asarray(folds)
    for f in np.unique(folds):
        mask = folds == f
        E_out[mask] = _expand_block(E[mask], k=k, alpha=alpha, tau_qe=tau_qe)
    return E_out
