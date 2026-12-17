from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.stage2_retrieval.query_expansion import _dense_top_k

_BYTE_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def faiss_top_k(
    E: np.ndarray,
    k: int,
    index_output_path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    E = np.ascontiguousarray(E, dtype=np.float32)
    if index_output_path is not None:
        try:
            import faiss

            Path(index_output_path).parent.mkdir(parents=True, exist_ok=True)
            index = faiss.IndexFlatIP(E.shape[1])
            index.add(E)
            faiss.write_index(index, str(index_output_path))
        except ImportError:
            pass
    return _dense_top_k(E, k)


def sparse_cosine_top_k(E_tfidf: csr_matrix, k: int, chunk_size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    n = E_tfidf.shape[0]
    k_eff = min(k, n)
    sims = np.empty((n, k_eff), dtype=np.float32)
    idxs = np.empty((n, k_eff), dtype=np.int64)
    E_T = E_tfidf.T.tocsc()

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        scores = (E_tfidf[start:end] @ E_T).toarray()
        part = np.argpartition(-scores, k_eff - 1, axis=1)[:, :k_eff]
        row_scores = np.take_along_axis(scores, part, axis=1)
        order = np.argsort(-row_scores, axis=1)
        sims[start:end] = np.take_along_axis(row_scores, order, axis=1)
        idxs[start:end] = np.take_along_axis(part, order, axis=1)
    return sims, idxs


def hamming_distance(h1: str, h2: str) -> int:
    if not h1 or not h2:
        return 64
    return int(int(h1, 16) ^ int(h2, 16)).bit_count()


def build_phash_lookup(phash_list: list[str], max_hamming: int = 4, chunk_size: int = 1024) -> list[set[int]]:
    """Find all pairs with pHash Hamming distance <= max_hamming using vectorized XOR popcount."""
    n = len(phash_list)
    hashes = np.array([int(h, 16) if h else 0 for h in phash_list], dtype=np.uint64)
    valid = np.array([bool(h) for h in phash_list], dtype=bool)
    buckets: list[set[int]] = [set() for _ in range(n)]

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        xor_mat = hashes[start:end, None] ^ hashes[None, :]
        dist = _BYTE_POPCOUNT[xor_mat.view(np.uint8).reshape(end - start, n, 8)].sum(axis=2)
        valid_mask = valid[start:end, None] & valid[None, :]
        rows, cols = np.where((dist <= max_hamming) & valid_mask)
        for r, c in zip(rows.tolist(), cols.tolist()):
            u = start + r
            if u != c:
                buckets[u].add(c)
    return buckets


def _candidates_single_block(
    E_img: np.ndarray,
    E_txt: np.ndarray,
    E_tfidf: csr_matrix,
    phash_list: list[str],
    K_img: int,
    K_txt: int,
    K_tfidf: int,
    max_hamming: int,
) -> list[tuple[int, int]]:
    _, idx_i = faiss_top_k(E_img, K_img + 1) if K_img > 0 else (None, None)
    _, idx_t = faiss_top_k(E_txt, K_txt + 1) if K_txt > 0 else (None, None)
    _, idx_f = sparse_cosine_top_k(E_tfidf, K_tfidf + 1) if K_tfidf > 0 else (None, None)
    phash_buckets = build_phash_lookup(phash_list, max_hamming=max_hamming) if max_hamming >= 0 else [set() for _ in range(len(E_img))]

    pairs: list[tuple[int, int]] = []
    for u in range(len(E_img)):
        nbrs = set(phash_buckets[u])
        if idx_i is not None:
            nbrs.update(idx_i[u].tolist())
        if idx_t is not None:
            nbrs.update(idx_t[u].tolist())
        if idx_f is not None:
            nbrs.update(idx_f[u].tolist())
        nbrs.discard(u)
        for v in sorted(nbrs):
            pairs.append((u, v))
    return pairs


def generate_candidates(
    E_img: np.ndarray,
    E_txt: np.ndarray,
    E_tfidf: csr_matrix,
    phash_list: list[str],
    K_img: int = 30,
    K_txt: int = 30,
    K_tfidf: int = 20,
    max_hamming: int = 4,
    folds: np.ndarray | None = None,
    output_path: str | Path | None = None,
) -> list[tuple[int, int]]:
    """Multi-channel candidate union (Image + Text + TF-IDF + pHash) within each fold."""
    if folds is None:
        pairs = _candidates_single_block(
            E_img, E_txt, E_tfidf, phash_list, K_img, K_txt, K_tfidf, max_hamming
        )
    else:
        folds_arr = np.asarray(folds)
        pairs = []
        for f in np.unique(folds_arr):
            g_idx = np.where(folds_arr == f)[0]
            local_pairs = _candidates_single_block(
                E_img[g_idx],
                E_txt[g_idx],
                E_tfidf[g_idx],
                [phash_list[i] for i in g_idx],
                K_img,
                K_txt,
                K_tfidf,
                max_hamming,
            )
            pairs.extend((int(g_idx[u]), int(g_idx[v])) for u, v in local_pairs)

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(pairs, columns=["u", "v"]).to_parquet(output_path, index=False)
    return pairs
