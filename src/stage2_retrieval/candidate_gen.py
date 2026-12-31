from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

from src.stage2_retrieval.query_expansion import _dense_top_k

_BYTE_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_MIH_SHIFTS = (0, 16, 32, 48)


class MultiIndexHash64:
    """4x16-bit Multi-Index Hashing for exact 64-bit pHash lookup with Hamming <= 4.

    By pigeonhole principle, any 64-bit code within Hamming distance <= 4 differs
    by at most 1 bit in at least one 16-bit block (1 + 16 probes per block).
    """

    def __init__(self, values: np.ndarray, valid: np.ndarray | None = None):
        self.values = np.asarray(values, dtype=np.uint64)
        self.valid = np.ones(len(self.values), dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
        self.tables: list[dict[int, list[int]]] = [{}, {}, {}, {}]
        for idx in np.flatnonzero(self.valid):
            v = int(self.values[idx])
            for bi, sh in enumerate(_MIH_SHIFTS):
                key = (v >> sh) & 0xFFFF
                self.tables[bi].setdefault(key, []).append(int(idx))

    def query(self, q_val: int, max_hamming: int = 4) -> list[int]:
        if not self.valid.any():
            return []
        if max_hamming <= 4:
            cands: set[int] = set()
            q = int(q_val)
            for bi, sh in enumerate(_MIH_SHIFTS):
                tbl = self.tables[bi]
                chunk = (q >> sh) & 0xFFFF
                if chunk in tbl:
                    cands.update(tbl[chunk])
                for bit in range(16):
                    nb = chunk ^ (1 << bit)
                    if nb in tbl:
                        cands.update(tbl[nb])
            if not cands:
                return []
            idx_arr = np.fromiter(cands, dtype=np.int64, count=len(cands))
            xored = (self.values[idx_arr] ^ np.uint64(q)).view(np.uint8).reshape(len(idx_arr), 8)
            return idx_arr[_BYTE_POPCOUNT[xored].sum(axis=1) <= max_hamming].tolist()
        xored = (self.values ^ np.uint64(q_val)).view(np.uint8).reshape(len(self.values), 8)
        return np.flatnonzero((_BYTE_POPCOUNT[xored].sum(axis=1) <= max_hamming) & self.valid).tolist()


def build_faiss_index(
    E: np.ndarray,
    mode: str = "auto",
    hnsw_threshold: int = 200_000,
    hnsw_m: int = 32,
    ef_search: int = 64,
    nlist: int | None = None,
    pq_m: int = 32,
    nprobe: int = 16,
):
    """Build exact or ANN FAISS inner-product index based on gallery scale."""
    import faiss

    E = np.ascontiguousarray(E, dtype=np.float32)
    n, dim = E.shape
    resolved = ("hnsw" if n >= hnsw_threshold else "flat") if mode == "auto" else mode.lower()
    if resolved == "flat":
        idx = faiss.IndexFlatIP(dim)
        idx.add(E)
        return idx, "flat"
    if resolved == "hnsw":
        idx = faiss.IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
        idx.hnsw.efSearch = ef_search
        idx.add(E)
        return idx, "hnsw"
    if resolved == "ivfpq":
        nlist_eff = nlist or max(64, min(4096, int(np.sqrt(max(n, 1)) * 2)))
        quantizer = faiss.IndexFlatIP(dim)
        idx = faiss.IndexIVFPQ(quantizer, dim, nlist_eff, pq_m, 8, faiss.METRIC_INNER_PRODUCT)
        train_n = min(n, max(nlist_eff * 32, 16384))
        idx.train(E[:train_n])
        idx.add(E)
        idx.nprobe = nprobe
        return idx, "ivfpq"
    raise ValueError(f"Unsupported FAISS index mode: {mode}")


def build_multimodal_embeddings(
    E_img: np.ndarray,
    E_txt: np.ndarray,
    w_img: float = 1.0,
    w_txt: float = 1.0,
) -> np.ndarray:
    """Build L2-normalized concatenated multimodal embeddings for joint retrieval."""
    E_mm = np.hstack([
        np.asarray(E_img, dtype=np.float32) * float(w_img),
        np.asarray(E_txt, dtype=np.float32) * float(w_txt),
    ])
    norms = np.linalg.norm(E_mm, axis=1, keepdims=True)
    return (E_mm / (norms + 1e-12)).astype(np.float32)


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
    if k <= 0 or n == 0:
        return np.empty((n, 0), dtype=np.float32), np.empty((n, 0), dtype=np.int64)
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
    buckets: list[set[int]] = [set() for _ in range(n)]
    if max_hamming < 0 or n == 0:
        return buckets

    hashes = np.array([int(h, 16) if h else 0 for h in phash_list], dtype=np.uint64)
    valid = np.array([bool(h) for h in phash_list], dtype=bool)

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


def _collect_block_context(
    g_idx: np.ndarray,
    E_img_blk: np.ndarray,
    E_txt_blk: np.ndarray,
    E_tfidf_blk: csr_matrix,
    phash_blk: list[str],
    E_mm_blk: np.ndarray | None,
    K_img: int,
    K_txt: int,
    K_tfidf: int,
    K_mm: int,
    max_hamming: int,
    k_nbr2: int,
    ctx: dict,
) -> list[tuple[int, int]]:
    si, ii = faiss_top_k(E_img_blk, K_img + 1) if K_img > 0 else (np.empty((len(g_idx), 0), np.float32), np.empty((len(g_idx), 0), np.int64))
    st, it = faiss_top_k(E_txt_blk, K_txt + 1) if K_txt > 0 else (np.empty((len(g_idx), 0), np.float32), np.empty((len(g_idx), 0), np.int64))
    sf, if_ = sparse_cosine_top_k(E_tfidf_blk, K_tfidf + 1) if K_tfidf > 0 else (np.empty((len(g_idx), 0), np.float32), np.empty((len(g_idx), 0), np.int64))
    if E_mm_blk is not None and K_mm > 0:
        sm, im = faiss_top_k(E_mm_blk, K_mm + 1)
    else:
        sm, im = np.empty((len(g_idx), 0), np.float32), np.empty((len(g_idx), 0), np.int64)
    ph_b = build_phash_lookup(phash_blk, max_hamming=max_hamming)

    def _fill_channel(sims_mat, idxs_mat, r5_arr, r15_arr, rank_dicts, sp_rows, sp_cols, sp_vals):
        if sims_mat.shape[1] == 0:
            return
        for lu in range(len(g_idx)):
            gu = int(g_idx[lu])
            ns = []
            rk = 1
            for sc, lv in zip(sims_mat[lu], idxs_mat[lu]):
                if lv == lu or lv < 0:
                    continue
                gv = int(g_idx[lv])
                rank_dicts[gu][gv] = rk
                fsc = float(sc)
                ns.append(fsc)
                if rk <= k_nbr2:
                    sp_rows.append(gu)
                    sp_cols.append(gv)
                    sp_vals.append(max(fsc, 0.0) ** 2)
                rk += 1
            if ns:
                r5_arr[gu] = float(np.mean(ns[:5]))
                if r15_arr is not None:
                    r15_arr[gu] = float(np.mean(ns[:15]))

    _fill_channel(si, ii, ctx["r5_img"], ctx["r15_img"], ctx["rank_img"], ctx["sp_img"][0], ctx["sp_img"][1], ctx["sp_img"][2])
    _fill_channel(st, it, ctx["r5_txt"], ctx["r15_txt"], ctx["rank_txt"], ctx["sp_txt"][0], ctx["sp_txt"][1], ctx["sp_txt"][2])
    _fill_channel(sm, im, ctx["r5_mm"], ctx["r15_mm"], ctx["rank_mm"], ctx["sp_mm"][0], ctx["sp_mm"][1], ctx["sp_mm"][2])
    _fill_channel(sf, if_, ctx["r5_tf"], None, ctx["rank_tf"], ctx["sp_tf"][0], ctx["sp_tf"][1], ctx["sp_tf"][2])

    pairs: list[tuple[int, int]] = []
    for lu in range(len(g_idx)):
        gu = int(g_idx[lu])
        nbrs = set(ii[lu].tolist()) | set(it[lu].tolist()) | set(if_[lu].tolist()) | ph_b[lu]
        if im.shape[1] > 0:
            nbrs |= set(im[lu].tolist())
        nbrs.discard(lu)
        for lv in sorted(nbrs):
            gv = int(g_idx[lv])
            pairs.append((gu, gv))
            ctx["cand_sets"][gu].add(gv)
    return pairs


def generate_candidates_with_context(
    E_img: np.ndarray,
    E_txt: np.ndarray,
    E_tfidf: csr_matrix,
    phash_list: list[str],
    K_img: int = 50,
    K_txt: int = 50,
    K_tfidf: int = 35,
    K_mm: int = 50,
    E_mm: np.ndarray | None = None,
    max_hamming: int = 4,
    k_nbr2: int = 15,
    folds: np.ndarray | None = None,
    output_path: str | Path | None = None,
) -> tuple[list[tuple[int, int]], dict]:
    """Multi-channel candidate union (Image + Text + Multimodal + TF-IDF + pHash) + retrieval context for Stage 3."""
    n = len(E_img)
    if E_mm is None and K_mm > 0:
        E_mm = build_multimodal_embeddings(E_img, E_txt)

    ctx = {
        "r5_img": np.zeros(n, dtype=np.float32),
        "r15_img": np.zeros(n, dtype=np.float32),
        "r5_txt": np.zeros(n, dtype=np.float32),
        "r15_txt": np.zeros(n, dtype=np.float32),
        "r5_mm": np.zeros(n, dtype=np.float32),
        "r15_mm": np.zeros(n, dtype=np.float32),
        "r5_tf": np.zeros(n, dtype=np.float32),
        "rank_img": [{} for _ in range(n)],
        "rank_txt": [{} for _ in range(n)],
        "rank_mm": [{} for _ in range(n)],
        "rank_tf": [{} for _ in range(n)],
        "cand_sets": [set() for _ in range(n)],
        "sp_img": ([], [], []),
        "sp_txt": ([], [], []),
        "sp_mm": ([], [], []),
        "sp_tf": ([], [], []),
    }

    if folds is None:
        g_idx = np.arange(n, dtype=np.int64)
        pairs = _collect_block_context(
            g_idx, E_img, E_txt, E_tfidf, phash_list, E_mm,
            K_img, K_txt, K_tfidf, K_mm, max_hamming, k_nbr2, ctx,
        )
    else:
        folds_arr = np.asarray(folds)
        pairs = []
        for f in np.unique(folds_arr):
            g_idx = np.where(folds_arr == f)[0]
            pairs.extend(
                _collect_block_context(
                    g_idx,
                    E_img[g_idx],
                    E_txt[g_idx],
                    E_tfidf[g_idx],
                    [phash_list[i] for i in g_idx],
                    E_mm[g_idx] if E_mm is not None else None,
                    K_img, K_txt, K_tfidf, K_mm, max_hamming, k_nbr2, ctx,
                )
            )

    for key, mat_key in (("sp_img", "A_img"), ("sp_txt", "A_txt"), ("sp_mm", "A_mm"), ("sp_tf", "A_tf")):
        rows, cols, vals = ctx.pop(key)
        mat = csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)
        ctx[mat_key] = normalize(mat, norm="l2", axis=1)

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(pairs, columns=["u", "v"]).to_parquet(output_path, index=False)
    return pairs, ctx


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
    K_mm: int = 0,
    E_mm: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Multi-channel candidate union (backward-compatible wrapper)."""
    pairs, _ = generate_candidates_with_context(
        E_img, E_txt, E_tfidf, phash_list,
        K_img=K_img, K_txt=K_txt, K_tfidf=K_tfidf, K_mm=K_mm, E_mm=E_mm,
        max_hamming=max_hamming, folds=folds, output_path=output_path,
    )
    return pairs
