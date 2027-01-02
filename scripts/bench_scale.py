"""Scale benchmark for Stage 2 retrieval: FAISS (FlatIP vs HNSW vs IVFPQ) & pHash (Linear vs MIH).

Uses real 512-d vectors from models/productmatch_deploy_v3 when present (synthetic fallback otherwise).
For 5M scale on 16 GB RAM hosts, builds IVFPQ incrementally in chunks without holding 10 GB of raw float32.
"""
import argparse
import ctypes
import gc
import json
import os
import sys
import time
from pathlib import Path

try:
    import resource
except ImportError:  # Windows has no POSIX resource module
    resource = None

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.stage2_retrieval.candidate_gen import _BYTE_POPCOUNT, MultiIndexHash64, build_faiss_index


def _rss_mb() -> float:
    if resource is not None:
        val = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return val / (1024 * 1024) if sys.platform == "darwin" else val / 1024.0
    if os.name == "nt":
        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        hproc = k32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize / (1024.0 * 1024.0)
    return 0.0


def _load_seed_vectors(n_seed: int = 8192, dim: int = 512) -> np.ndarray:
    p = ROOT / "models/productmatch_deploy_v3/gallery_txt_emb.npy"
    if p.exists():
        arr = np.load(p)[:n_seed].astype(np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return np.ascontiguousarray(arr / np.maximum(norms, 1e-12))
    rng = np.random.default_rng(42)
    arr = rng.normal(size=(n_seed, dim)).astype(np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True)
    return arr


def _tile_with_jitter(seed: np.ndarray, n_total: int, rng: np.random.Generator) -> np.ndarray:
    reps = (n_total + len(seed) - 1) // len(seed)
    E = np.tile(seed, (reps, 1))[:n_total].copy()
    E += rng.normal(scale=0.05, size=E.shape).astype(np.float32)
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    return np.ascontiguousarray(E)


def _measure_search(index, queries: np.ndarray, k: int = 80) -> dict:
    # Warmup
    index.search(queries[:5], k)
    lats = []
    for i in range(len(queries)):
        t0 = time.perf_counter()
        index.search(queries[i : i + 1], k)
        lats.append((time.perf_counter() - t0) * 1000.0)
    return {
        "p50_ms": round(float(np.percentile(lats, 50)), 2),
        "p95_ms": round(float(np.percentile(lats, 95)), 2),
    }


def _bench_phash(sizes: list[int], n_queries: int = 40) -> list[dict]:
    rng = np.random.default_rng(123)
    out = []
    for n in sizes:
        vals = rng.integers(0, np.uint64(2**63), size=n, dtype=np.uint64)
        qs = vals[:n_queries].copy()
        # Flip 0..4 bits on half the queries so lookups hit real buckets
        for i in range(n_queries // 2):
            for bit in rng.choice(64, size=int(rng.integers(0, 5)), replace=False):
                qs[i] ^= np.uint64(1) << np.uint64(bit)

        lin_lats = []
        for q in qs[: min(n_queries, 20)]:
            t0 = time.perf_counter()
            xored = (vals ^ q).view(np.uint8).reshape(len(vals), 8)
            _ = np.flatnonzero(_BYTE_POPCOUNT[xored].sum(axis=1) <= 4)
            lin_lats.append((time.perf_counter() - t0) * 1000.0)

        t_build = time.perf_counter()
        mih = MultiIndexHash64(vals)
        build_s = time.perf_counter() - t_build
        mih_lats = []
        for q in qs:
            t0 = time.perf_counter()
            _ = mih.query(int(q), max_hamming=4)
            mih_lats.append((time.perf_counter() - t0) * 1000.0)

        out.append({
            "n": n,
            "linear_p50_ms": round(float(np.percentile(lin_lats, 50)), 2),
            "mih_p50_ms": round(float(np.percentile(mih_lats, 50)), 3),
            "mih_p95_ms": round(float(np.percentile(mih_lats, 95)), 3),
            "mih_build_s": round(build_s, 2),
        })
        del mih, vals
        gc.collect()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="100000,1000000", help="Comma-separated sizes for Flat/HNSW/IVFPQ")
    ap.add_argument("--include-5m-ivfpq", action="store_true", help="Benchmark 5M streamed IVFPQ (<1 GB index RAM)")
    ap.add_argument("--queries", type=int, default=40)
    args = ap.parse_args()

    sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]
    seed = _load_seed_vectors()
    dim = seed.shape[1]
    rng = np.random.default_rng(42)
    queries = np.ascontiguousarray(seed[: args.queries])
    results = {"dim": dim, "faiss": [], "phash": []}

    for n in sizes:
        E = _tile_with_jitter(seed, n, rng)
        raw_mb = round(E.nbytes / (1024 * 1024), 1)
        modes = ["flat", "hnsw", "ivfpq"] if n <= 1_000_000 else ["ivfpq"]
        for mode in modes:
            t0 = time.perf_counter()
            idx, used = build_faiss_index(E, mode=mode, hnsw_m=16, ef_search=64, nlist=1024 if n >= 500_000 else 256, pq_m=32, nprobe=16)
            build_s = round(time.perf_counter() - t0, 2)
            lat = _measure_search(idx, queries, k=80)
            row = {"n": n, "index": used, "raw_mb": raw_mb, "est_idx_mb": round(n * (32 if used == "ivfpq" else dim * 4) / (1024 * 1024), 1), "build_s": build_s, **lat}
            results["faiss"].append(row)
            print(f"FAISS n={n:>9,} | {used:<5} | build={build_s:>6.2f}s | p50={lat['p50_ms']:>6.2f}ms | p95={lat['p95_ms']:>6.2f}ms | est_idx={row['est_idx_mb']}MB", flush=True)
            del idx
            gc.collect()
        del E
        gc.collect()

    if args.include_5m_ivfpq:
        n_total, nlist, pq_m, chunk = 5_000_000, 2048, 32, 250_000
        quantizer = faiss.IndexFlatIP(dim)
        idx = faiss.IndexIVFPQ(quantizer, dim, nlist, pq_m, 8, faiss.METRIC_INNER_PRODUCT)
        t0 = time.perf_counter()
        idx.train(_tile_with_jitter(seed, 65_536, rng))
        for start in range(0, n_total, chunk):
            idx.add(_tile_with_jitter(seed, min(chunk, n_total - start), rng))
        idx.nprobe = 16
        build_s = round(time.perf_counter() - t0, 2)
        lat = _measure_search(idx, queries, k=80)
        row = {"n": n_total, "index": "ivfpq_streamed", "raw_mb": round(n_total * dim * 4 / (1024 * 1024), 1), "est_idx_mb": round(n_total * pq_m / (1024 * 1024), 1), "build_s": build_s, **lat}
        results["faiss"].append(row)
        print(f"FAISS n={n_total:>9,} | ivfpq | build={build_s:>6.2f}s | p50={lat['p50_ms']:>6.2f}ms | p95={lat['p95_ms']:>6.2f}ms | est_idx={row['est_idx_mb']}MB", flush=True)
        del idx
        gc.collect()

    ph_sizes = sorted(set(sizes + ([5_000_000] if args.include_5m_ivfpq else [])))
    results["phash"] = _bench_phash(ph_sizes, n_queries=args.queries)
    for r in results["phash"]:
        print(f"pHash n={r['n']:>9,} | linear_p50={r['linear_p50_ms']:>6.2f}ms | mih_p50={r['mih_p50_ms']:>6.3f}ms | mih_p95={r['mih_p95_ms']:>6.3f}ms | build={r['mih_build_s']}s", flush=True)

    results["peak_rss_mb"] = round(_rss_mb(), 1)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
