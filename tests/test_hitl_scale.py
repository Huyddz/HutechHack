"""Shift-left tests for HITL 3-zone routing, feedback persistence, MIH pHash, and FAISS scaling."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from starlette.requests import Request

from src.stage2_retrieval.candidate_gen import _BYTE_POPCOUNT, MultiIndexHash64, build_faiss_index


def test_mih_exact_match_with_bruteforce():
    rng = np.random.default_rng(7)
    n = 2000
    vals = rng.integers(0, np.uint64(2**63), size=n, dtype=np.uint64)
    # Plant exact and near-boundary neighbors at Hamming distances 0, 1, 4, 5
    base = int(vals[0])
    for idx, flips in ((1, []), (2, [3]), (3, [0, 17, 33, 49]), (4, [0, 16, 32, 48]), (5, [0, 1, 16, 32, 48])):
        v = base
        for b in flips:
            v ^= 1 << b
        vals[idx] = np.uint64(v)
    valid = np.ones(n, dtype=bool)
    valid[10] = False

    mih = MultiIndexHash64(vals, valid)
    for q in [base, int(vals[100]), int(vals[500])]:
        got = set(mih.query(q, max_hamming=4))
        xored = (vals ^ np.uint64(q)).view(np.uint8).reshape(n, 8)
        expected = set(np.flatnonzero((_BYTE_POPCOUNT[xored].sum(axis=1) <= 4) & valid).tolist())
        assert got == expected
    assert 4 in set(mih.query(base, max_hamming=4))
    assert 5 not in set(mih.query(base, max_hamming=4))
    assert 10 not in set(mih.query(int(vals[10]), max_hamming=4))


def test_build_faiss_index_auto_and_modes():
    pytest.importorskip("faiss")
    rng = np.random.default_rng(42)
    E = rng.normal(size=(512, 32)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)

    idx_f, m_f = build_faiss_index(E, mode="auto", hnsw_threshold=1000)
    assert m_f == "flat"
    sims, idxs = idx_f.search(E[:1], 5)
    assert idxs[0, 0] == 0 and sims[0, 0] > 0.999

    idx_h, m_h = build_faiss_index(E, mode="auto", hnsw_threshold=200, hnsw_m=16)
    assert m_h == "hnsw"
    _, h_idxs = idx_h.search(E[:1], 5)
    assert h_idxs[0, 0] == 0

    idx_p, m_p = build_faiss_index(E, mode="ivfpq", nlist=8, pq_m=8, nprobe=8)
    assert m_p == "ivfpq"
    _, p_idxs = idx_p.search(E[:1], 5)
    assert p_idxs.shape == (1, 5)

    with pytest.raises(ValueError):
        build_faiss_index(E, mode="invalid_mode")


def _make_stub_engine(tmp_path: Path, probs: list[float], conflicts: list[int], posting_ids: list[str]):
    pytest.importorskip("torch")
    import engine as eng_mod

    eng = object.__new__(eng_mod.ProductMatchEngine)
    eng.cfg = {"best_tau": 0.75, "tau_by_mode": {"clean": 0.75, "no_img": 0.60, "no_txt": 0.80}, "emb_dim": 4, "k_top": 5, "feature_cols": ["s_img"]}
    eng.opt_models = []
    eng.opt_cfg = None
    eng.v6_models = []
    eng.v6_cfg = None
    eng.cb_reranker = None
    eng.cross_encoder = None
    eng.has_separate_tfidf = False
    eng.feedback_path = str(tmp_path / "feedback.jsonl")
    eng.shadow_path = str(tmp_path / "shadow_index.jsonl")
    eng.state_db_path = str(tmp_path / "productmatch_state.db")
    eng.snapshot_dir = str(tmp_path / "shadow_snapshots")
    eng.shadow_ttl_sec = 86400.0
    eng.shadow_max_items = 500
    eng.shadow_version = 0
    eng.last_seq_id = 0
    eng._init_state_db()
    eng.must_not_link = eng._load_must_not_link()
    eng.must_link = eng._load_must_link()
    eng._shadow_items = []
    eng.tau_low_by_mode = {"clean": 0.40, "no_img": 0.45, "no_txt": 0.40}
    eng.gallery_df = pd.DataFrame({
        "posting_id": posting_ids,
        "title": [f"Product {p} test title long enough" for p in posting_ids],
        "image": ["" for _ in posting_ids],
        "image_phash": ["" for _ in posting_ids],
        "label_group": [None for _ in posting_ids],
    })
    eng.gallery_img_emb = np.zeros((len(posting_ids), 4), dtype=np.float32)
    eng.gallery_txt_emb = np.zeros((len(posting_ids), 4), dtype=np.float32)
    eng._gallery_has_img = np.zeros(len(posting_ids), dtype=bool)
    eng._gallery_has_txt = np.ones(len(posting_ids), dtype=bool)
    eng._gallery_sources = ["pricerunner"] * len(posting_ids)
    eng._gallery_norm_titles = eng.gallery_df["title"].tolist()
    eng._phash_u64 = np.zeros(len(posting_ids), dtype=np.uint64)
    eng._phash_valid = np.zeros(len(posting_ids), dtype=bool)
    eng._phash_mih = MultiIndexHash64(eng._phash_u64, eng._phash_valid)
    eng.gallery_attrs = [
        {"storage": None, "weight": None, "volume": None, "pack": None,
         "storage_all": [256.0] if conflicts[i] else [128.0],
         "weight_all": [], "volume_all": [], "pack_all": [],
         "tiers": set(), "model_codes": set(), "product_type": None}
        for i in range(len(posting_ids))
    ]
    eng.device = "cpu"
    class _FakeEnc(dict):
        def to(self, _): return self
    eng.tokenizer = lambda *a, **kw: _FakeEnc(input_ids=None, attention_mask=None)
    eng.txt_model = SimpleNamespace(extract=lambda *a, **kw: SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.ones((1, 4), dtype=np.float32))))
    eng.idx_txt = SimpleNamespace(search=lambda q, k: (np.full((1, len(posting_ids)), 0.9, dtype=np.float32), np.arange(len(posting_ids), dtype=np.int64)[None, :]))
    from scipy.sparse import csr_matrix
    zero_sp = csr_matrix((len(posting_ids), 1), dtype=np.float32)
    eng.gallery_tfidf = zero_sp
    eng.tfidf_vecs = {
        "word": SimpleNamespace(transform=lambda xs: csr_matrix((1, 1), dtype=np.float32)),
        "char": SimpleNamespace(transform=lambda xs: csr_matrix((1, 0), dtype=np.float32)),
    }
    eng.reranker = SimpleNamespace(predict=lambda df: np.asarray(probs[: len(df)], dtype=np.float64))
    return eng


def test_hitl_three_zones_and_must_not_link(tmp_path: Path):
    eng = _make_stub_engine(
        tmp_path,
        probs=[0.92, 0.88, 0.55, 0.25],
        conflicts=[0, 1, 0, 0],
        posting_ids=["p_match", "p_conflict_hi", "p_gray", "p_low"],
    )
    out = eng.search(title="apple iphone 128gb test long query", tau=0.75, query_id="q_1")
    assert [x["posting_id"] for x in out["matches"]] == ["p_match"]
    assert {x["posting_id"] for x in out["needs_review"]} == {"p_conflict_hi", "p_gray"}
    assert [x["decision"] for x in out["needs_review"] if x["posting_id"] == "p_conflict_hi"] == ["NEEDS_REVIEW_CONFLICT"]
    assert [x["decision"] for x in out["needs_review"] if x["posting_id"] == "p_gray"] == ["NEEDS_REVIEW"]
    assert out["tau_low"] == 0.45 and out["tau_high"] == 0.75

    # Feedback 'reject' immediately persists to JSONL and blocks rematching in RAM
    eng.record_feedback("q_1", "p_match", "reject", reason="wrong color")
    out2 = eng.search(title="apple iphone 128gb test long query", tau=0.75, query_id="q_1")
    assert out2["matches"] == []
    assert any(x["posting_id"] == "p_match" and x["decision"] == "REJECTED_FEEDBACK" for x in out2["rejected_hard_negatives"])
    saved = json.loads(Path(eng.feedback_path).read_text(encoding="utf-8").strip())
    assert saved["decision"] == "reject" and saved["reason"] == "wrong color"

    # Reload picks up persisted must_not_link
    assert ("q_1", "p_match") in eng._load_must_not_link()

    # Feedback 'match' (Duyệt) immediately moves gray-zone candidate into matches with APPROVED_FEEDBACK
    eng.record_feedback("q_1", "p_gray", "match", reason="verified")
    out3 = eng.search(title="apple iphone 128gb test long query", tau=0.75, query_id="q_1")
    assert any(x["posting_id"] == "p_gray" and "APPROVED_FEEDBACK" in x["reason_codes"] for x in out3["matches"])
    assert all(x["posting_id"] != "p_gray" for x in out3["needs_review"])
    assert ("q_1", "p_gray") in eng._load_must_link()


def test_feedback_endpoint_validation(tmp_path: Path, monkeypatch):
    pytest.importorskip("torch")
    import app as app_mod

    fake_path = tmp_path / "fb.jsonl"
    monkeypatch.setattr(app_mod.engine, "feedback_path", str(fake_path))
    monkeypatch.setattr(app_mod.engine, "must_not_link", set())
    req = Request({"type": "http", "method": "POST", "path": "/api/feedback", "headers": [], "client": ("127.0.0.1", 12345)})

    with pytest.raises(HTTPException) as exc:
        app_mod.submit_feedback(req, query_id="q1", candidate_id="c1", decision="maybe", reason="")
    assert exc.value.status_code == 400

    with pytest.raises(HTTPException) as exc:
        app_mod.submit_feedback(req, query_id="", candidate_id="c1", decision="reject", reason="")
    assert exc.value.status_code == 400

    res = app_mod.submit_feedback(req, query_id="q1", candidate_id="c1", decision="reject", reason="diff spec")
    assert res["ok"] is True and res["must_not_link_count"] == 1
    assert ("q1", "c1") in app_mod.engine.must_not_link


def test_out_of_catalog_and_no_img_tau_low(tmp_path: Path):
    eng = _make_stub_engine(
        tmp_path,
        probs=[0.42, 0.30, 0.15],
        conflicts=[0, 0, 0],
        posting_ids=["p_a", "p_b", "p_c"],
    )
    out = eng.search(title="apple iphone 128gb test long query", query_id="q_ooc")
    assert eng.tau_low_by_mode["no_img"] == 0.45
    assert out["tau_low"] == 0.45
    assert out["catalog_status"] == "OUT_OF_CATALOG"
    assert out["matches"] == []
    assert out["needs_review"] == []
    assert len(out["nearest_suggestions"]) > 0
    assert out["nearest_suggestions"][0]["posting_id"] == "p_a"


def test_shadow_ingest_and_search(tmp_path: Path):
    eng = _make_stub_engine(
        tmp_path,
        probs=[0.20],
        conflicts=[0],
        posting_ids=["p_old"],
    )
    vecs = {"TestShadowPhone": np.array([1, 0, 0, 0], dtype=np.float32), "TestShadowLaptop": np.array([0, 1, 0, 0], dtype=np.float32)}
    class _Tok(dict):
        def to(self, _): return self
    eng.tokenizer = lambda text, *a, **kw: _Tok(input_ids=text, attention_mask=None)
    eng.txt_model = SimpleNamespace(extract=lambda inp, _m: SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.array([vecs["TestShadowLaptop"] if "Laptop" in str(inp) else vecs["TestShadowPhone"]], dtype=np.float32))))
    info = eng.ingest_item(title="TestShadowPhone Z99 512GB", posting_id="sh_z99", brand="TestBrand")
    assert info["source"] == "shadow" and info["posting_id"] == "sh_z99"
    assert info["seq_id"] == 1 and info["version"] == 1
    out = eng.search(title="TestShadowPhone Z99 512GB", query_id="q_sh")
    hit = next((x for x in out["matches"] + out["needs_review"] if x["posting_id"] == "sh_z99"), None)
    assert hit is not None and hit["source"] == "shadow" and hit["is_shadow"] is True

    # Second ingest appends to WAL (seq_id=2) and swaps symlink atomically to v2
    info2 = eng.ingest_item(title="TestShadowLaptop X1 1TB", posting_id="sh_x1", brand="TestBrand")
    assert info2["seq_id"] == 2 and info2["version"] == 2
    wal_lines = [json.loads(l) for l in Path(eng.shadow_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [w["seq_id"] for w in wal_lines] == [1, 2]

    # SQLite WAL reload preserves both SKUs, vectors, and metadata
    assert Path(eng.state_db_path).is_file()
    reloaded = eng._load_shadow()
    assert {r["posting_id"] for r in reloaded} == {"sh_z99", "sh_x1"}
    assert reloaded[0]["txt_emb"].shape == (4,)
    assert isinstance(reloaded[0]["attrs"]["brands"], set)

    # Atomic snapshot symlink & manifest match latest version
    cur_link = Path(eng.snapshot_dir) / "current"
    assert cur_link.is_symlink() and os.readlink(cur_link) == "v2"
    manifest = json.loads((Path(eng.snapshot_dir) / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["current_version"] == 2 and manifest["last_seq_id"] == 2 and manifest["count"] == 2


def test_ingest_endpoint_empty_returns_400():
    import asyncio
    pytest.importorskip("torch")
    import app as app_mod

    req = Request({"type": "http", "method": "POST", "path": "/api/ingest", "headers": [], "client": ("127.0.0.1", 12346)})
    with pytest.raises(HTTPException) as exc:
        asyncio.run(app_mod.ingest_product(req, title="", posting_id="", brand="", file=None))
    assert exc.value.status_code == 400


def test_shadow_hardening_dedup_isolation_and_units(tmp_path: Path):
    from src.stage0_data.attr_extractor import normalize_units, normalize_search_text

    # D. Canonical unit normalization
    assert normalize_units("Coffee 0.5 kg") == "Coffee 500g"
    assert normalize_units("Coffee 0,5kg") == "Coffee 500g"
    assert normalize_units("Coffee 500 gr") == "Coffee 500g"
    assert normalize_units("Milk 0.22 L") == "Milk 220ml"
    assert normalize_search_text("sạc dự phòng 10000 mah") == "powerbank 10000mah"

    eng = _make_stub_engine(tmp_path, probs=[0.20], conflicts=[0], posting_ids=["p_old"])
    from collections import OrderedDict
    eng._session_shadow = OrderedDict()
    eng.session_max_count = 500
    eng.session_max_items = 50
    eng.session_ttl_sec = 3600.0

    # C. Session isolation + B. Idempotent dedup
    r1 = eng.ingest_item(title="Coffee 0.5 kg Arabica", posting_id="s1", session_id="sess_A")
    r2 = eng.ingest_item(title="Coffee 500 gr Arabica", posting_id="s2", session_id="sess_A")
    assert r1["scope"] == "session" and r1["has_image"] is False and r1["has_text"] is True
    assert r2["deduplicated"] is True and r2["posting_id"] == "s1"
    # Session B must NOT see Session A's Hot Tier item
    hits_b = eng._search_shadow(None, np.ones((1, 4), dtype=np.float32), None, {}, "q:coffee", 0.75, 0.45, True, mode="no_img", session_id="sess_B")
    assert hits_b == []
    # A. Mode no_txt must drop text-only shadow items immediately (no fake Img score)
    hits_no_txt = eng._search_shadow(np.ones((1, 4), dtype=np.float32), None, None, {}, "q:img", 0.80, 0.40, True, mode="no_txt", session_id="sess_A")
    assert hits_no_txt == []
    # A. Text-only shadow hit cannot auto-match (capped at NEEDS_REVIEW with SHADOW_CAP_REVIEW)
    hits_a = eng._search_shadow(None, np.ones((1, 4), dtype=np.float32), None, {}, "q:coffee", 0.60, 0.45, True, mode="no_img", session_id="sess_A")
    assert len(hits_a) == 1 and hits_a[0]["decision"] == "NEEDS_REVIEW" and "SHADOW_CAP_REVIEW" in hits_a[0]["reason_codes"]

    # C. Magic bytes validator rejects non-images
    import app as app_mod
    assert app_mod._is_valid_image_magic(b"\xff\xd8\xff\xe0abc") is True
    assert app_mod._is_valid_image_magic(b"\x89PNG\r\n\x1a\nabc") is True
    assert app_mod._is_valid_image_magic(b"NOT_AN_IMAGE_PAYLOAD") is False


def test_windows_lgb_crlf_safe_loader_and_v6_xgb_bundle(tmp_path: Path):
    pytest.importorskip("torch")
    from engine import ProductMatchEngine, load_lgb_booster

    src_model = Path("models/productmatch_v6_identity_84k/stage3_v6_fold0_lgb.txt")
    if src_model.is_file():
        crlf_copy = tmp_path / "crlf_model.txt"
        raw = src_model.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        crlf_copy.write_bytes(raw)
        booster = load_lgb_booster(crlf_copy)
        assert booster.num_feature() == 96

        stub = ProductMatchEngine.create_lightweight("models/productmatch_deploy_v3")
        stub.tfidf_vecs = None
        loaded, cfg, _ = stub._load_opt_bundle("models/productmatch_v6_identity_84k")
        kinds = {k for k, _ in loaded}
        assert cfg is not None and "lgb" in kinds and "cat" in kinds
        try:
            import xgboost  # noqa: F401
            assert "xgb" in kinds
        except ImportError:
            pass
