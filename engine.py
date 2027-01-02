from collections import OrderedDict
import hashlib
import json
import os
import shutil
import sqlite3
import time
import faiss
import imagehash
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.sparse import hstack, load_npz
from transformers import AutoTokenizer

from models_def import (
    PARSER_SCHEMA_VERSION,
    ShopeeImageNet,
    ShopeeTextNet,
    build_unit_query_variants,
    compare_num_sets,
    compare_product_type,
    evaluate_pair_decision,
    extract_product_type,
    get_img_transform,
    is_identity_sufficient,
    normalize_search_text,
    parse_attributes_dict,
    query_token_stats,
)
from src.stage2_retrieval.candidate_gen import MultiIndexHash64


_BYTE_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def load_lgb_booster(path: str | os.PathLike) -> lgb.Booster:
    """Load LightGBM text model safely across OSes (normalizes Windows CRLF to LF)."""
    p = str(path)
    with open(p, "rb") as f:
        raw = f.read()
    if b"\r\n" in raw:
        return lgb.Booster(model_str=raw.replace(b"\r\n", b"\n").decode("utf-8"))
    return lgb.Booster(model_file=p)


class ProductMatchEngine:
    @classmethod
    def create_lightweight(cls, art_dir: str = "models/productmatch_deploy_v3") -> "ProductMatchEngine":
        """Create a headless engine instance when large binary artifacts (.npy/.pt) are not present."""
        inst = cls.__new__(cls)
        inst.art_dir = art_dir
        inst.device = "cpu"
        inst.artifacts_loaded = False
        cfg_path = os.path.join(art_dir, "system_config.json")
        if os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                inst.cfg = json.load(f)
        else:
            inst.cfg = {"img_model_name": "google/siglip2-base-patch16-224", "txt_model_name": "intfloat/multilingual-e5-base", "emb_dim": 512, "img_size": 224}
        inst.gallery_df = pd.DataFrame(columns=["posting_id", "title", "image", "source", "has_img", "has_txt"])
        inst.feedback_path = os.environ.get("PRODUCTMATCH_FEEDBACK_FILE", "data/processed/feedback.jsonl")
        inst.shadow_path = os.environ.get("PRODUCTMATCH_SHADOW_FILE", "data/processed/shadow_index.jsonl")
        inst.state_db_path = None
        inst.snapshot_dir = os.environ.get("PRODUCTMATCH_SNAPSHOT_DIR", "data/processed/shadow_snapshots")
        inst.shadow_ttl_sec = 86400.0
        inst.shadow_max_items = 500
        inst.shadow_version = 0
        inst.last_seq_id = 0
        inst.must_not_link = set()
        inst.must_link = set()
        inst._shadow_items = []
        inst._session_shadow = OrderedDict()
        inst.session_max_count = 500
        inst.session_max_items = 50
        inst.session_ttl_sec = 3600.0
        inst.tau_low_by_mode = {"clean": 0.40, "no_img": 0.45, "no_txt": 0.40}
        inst.cb_reranker = None
        inst.opt_models, inst.opt_cfg, inst.opt_tfidf = [], None, None
        inst.v6_models, inst.v6_cfg, inst.v6_tfidf = [], None, None
        return inst

    def __init__(self, art_dir: str = "models/productmatch_deploy_v3"):
        self.art_dir = art_dir
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.artifacts_loaded = True

        with open(f"{art_dir}/system_config.json", "r", encoding="utf-8") as f:
            self.cfg = json.load(f)

        self.gallery_df = pd.read_parquet(f"{art_dir}/gallery.parquet")
        self.gallery_img_emb = np.load(f"{art_dir}/gallery_img_emb.npy", mmap_mode="r")
        self.gallery_txt_emb = np.load(f"{art_dir}/gallery_txt_emb.npy", mmap_mode="r")
        w_path = f"{art_dir}/gallery_tfidf_word.npz"
        c_path = f"{art_dir}/gallery_tfidf_char.npz"
        self.has_separate_tfidf = os.path.exists(w_path) and os.path.exists(c_path)
        if self.has_separate_tfidf:
            self.gallery_tfidf_word = load_npz(w_path)
            self.gallery_tfidf_char = load_npz(c_path)
            self.gallery_tfidf = None
        else:
            self.gallery_tfidf = load_npz(f"{art_dir}/gallery_tfidf.npz")
            self.gallery_tfidf_word = None
            self.gallery_tfidf_char = None
        self.idx_img = faiss.read_index(f"{art_dir}/gallery_img.faiss")
        self.idx_txt = faiss.read_index(f"{art_dir}/gallery_txt.faiss")

        has_set_cols = all(
            c in self.gallery_df.columns
            for c in ("storage_all", "weight_all", "volume_all", "pack_all", "tiers", "model_codes", "attr_schema_version")
        ) and (self.gallery_df["attr_schema_version"] == PARSER_SCHEMA_VERSION).all()
        if has_set_cols:
            def _to_floats(v):
                if isinstance(v, str) and v:
                    return [float(x) for x in v.split("|") if x]
                if isinstance(v, (list, tuple, set, np.ndarray)):
                    return [float(x) for x in v if x is not None and not pd.isna(x)]
                return []

            def _to_strs(v):
                if isinstance(v, str) and v:
                    return set(v.split("|"))
                if isinstance(v, (list, tuple, set, np.ndarray)):
                    return set(v)
                return set()

            self.gallery_attrs = [
                {
                    "storage": getattr(r, "storage", None),
                    "ram": getattr(r, "ram", None),
                    "weight": getattr(r, "weight", None),
                    "volume": getattr(r, "volume", None),
                    "pack": getattr(r, "pack", None),
                    "battery_mah": getattr(r, "battery_mah", None),
                    "units_per_pack": getattr(r, "units_per_pack", None),
                    "pack_count": getattr(r, "pack_count", None),
                    "unit_weight_g": getattr(r, "unit_weight_g", None),
                    "unit_volume_ml": getattr(r, "unit_volume_ml", None),
                    "storage_all": _to_floats(r.storage_all),
                    "ram_all": _to_floats(getattr(r, "ram_all", "")),
                    "weight_all": _to_floats(r.weight_all),
                    "volume_all": _to_floats(r.volume_all),
                    "pack_all": _to_floats(r.pack_all),
                    "battery_mah_all": _to_floats(getattr(r, "battery_mah_all", "")),
                    "units_per_pack_all": [int(x) for x in _to_floats(getattr(r, "units_per_pack_all", ""))],
                    "pack_count_all": [int(x) for x in _to_floats(getattr(r, "pack_count_all", ""))],
                    "unit_weight_g_all": _to_floats(getattr(r, "unit_weight_g_all", "")),
                    "unit_volume_ml_all": _to_floats(getattr(r, "unit_volume_ml_all", "")),
                    "variant_tiers": _to_strs(getattr(r, "variant_tiers", "")),
                    "network_tiers": _to_strs(getattr(r, "network_tiers", "")),
                    "tiers": _to_strs(r.tiers),
                    "model_codes": _to_strs(r.model_codes),
                    "brands": _to_strs(getattr(r, "brands", "")),
                    "product_type": (str(r.product_type) if hasattr(r, "product_type") and pd.notna(r.product_type) and str(r.product_type) else None),
                }
                for r in self.gallery_df.itertuples()
            ]
        else:
            brands_col = self.gallery_df["brand"].tolist() if "brand" in self.gallery_df.columns else [None] * len(self.gallery_df)
            self.gallery_attrs = [
                parse_attributes_dict(t, explicit_brand=eb if pd.notna(eb) else None)
                for t, eb in zip(self.gallery_df["title"].fillna("").astype(str).tolist(), brands_col)
            ]
        self._gallery_norm_titles = (
            self.gallery_df["title_normalized"].fillna("").astype(str).tolist()
            if "title_normalized" in self.gallery_df.columns
            else [normalize_search_text(t) for t in self.gallery_df["title"].fillna("").astype(str).tolist()]
        )

        self._phash_u64 = np.zeros(len(self.gallery_df), dtype=np.uint64)
        self._phash_valid = np.zeros(len(self.gallery_df), dtype=bool)
        if "image_phash" in self.gallery_df.columns:
            for idx, ph in enumerate(self.gallery_df["image_phash"].fillna("").astype(str).values):
                if ph:
                    try:
                        self._phash_u64[idx] = int(ph, 16)
                        self._phash_valid[idx] = True
                    except ValueError:
                        pass
        self._phash_mih = MultiIndexHash64(self._phash_u64, self._phash_valid)
        # shortcut: single-node SQLite WAL + append-only JSONL WAL + atomic FAISS snapshots; move to PG + Redis + Vector DB for multi-node HA
        self.feedback_path = os.environ.get("PRODUCTMATCH_FEEDBACK_FILE", "data/processed/feedback.jsonl")
        self.shadow_path = os.environ.get("PRODUCTMATCH_SHADOW_FILE", "data/processed/shadow_index.jsonl")
        self.state_db_path = os.environ.get("PRODUCTMATCH_STATE_DB", "data/processed/productmatch_state.db")
        self.snapshot_dir = os.environ.get("PRODUCTMATCH_SNAPSHOT_DIR", "data/processed/shadow_snapshots")
        self.shadow_ttl_sec = 86400.0
        self.shadow_max_items = 500
        self.shadow_version = 0
        self.last_seq_id = 0
        self._init_state_db()
        self.must_not_link = self._load_must_not_link()
        self.must_link = self._load_must_link()
        self._shadow_items: list[dict] = self._load_shadow()
        self._session_shadow: OrderedDict[str, list[dict]] = OrderedDict()
        self.session_max_count = 500
        self.session_max_items = 50
        self.session_ttl_sec = 3600.0
        self.tau_low_by_mode = {"clean": 0.40, "no_img": 0.45, "no_txt": 0.40}

        # Per-row modality flags so text-only (PriceRunner) and image-only (Ecommerce) rows score cleanly
        if "has_img" in self.gallery_df.columns:
            self._gallery_has_img = self.gallery_df["has_img"].fillna(False).to_numpy(dtype=bool)
        else:
            self._gallery_has_img = np.linalg.norm(self.gallery_img_emb, axis=1) > 1e-6

        if "has_txt" in self.gallery_df.columns:
            self._gallery_has_txt = self.gallery_df["has_txt"].fillna(False).to_numpy(dtype=bool)
        else:
            self._gallery_has_txt = self.gallery_df["title"].fillna("").astype(str).str.strip().ne("").to_numpy(dtype=bool)

        if "source" in self.gallery_df.columns:
            self._gallery_sources = self.gallery_df["source"].fillna("shopee").astype(str).tolist()
        else:
            self._gallery_sources = ["shopee"] * len(self.gallery_df)

        self.img_tfms = get_img_transform(
            self.cfg["img_model_name"],
            self.cfg["img_size"],
            self.cfg.get("img_norm_mean"),
            self.cfg.get("img_norm_std"),
        )
        self.img_model = ShopeeImageNet(self.cfg["img_model_name"], self.cfg["emb_dim"]).to(self.device)
        self.img_model.load_state_dict(torch.load(f"{art_dir}/img_model_fold0.pt", map_location=self.device), strict=False)
        self.img_model.eval()

        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg["txt_model_name"])
        self.txt_model = ShopeeTextNet(self.cfg["txt_model_name"], self.cfg["emb_dim"]).to(self.device)
        self.txt_model.load_state_dict(torch.load(f"{art_dir}/txt_model_fold0.pt", map_location=self.device), strict=False)
        self.txt_model.eval()

        self.tfidf_vecs = joblib.load(f"{art_dir}/tfidf_vectorizers.joblib")
        self.reranker = load_lgb_booster(f"{art_dir}/lgb_reranker_best.txt")
        self.cb_reranker = None
        cb_path = f"{art_dir}/cb_reranker_best.cbm"
        if os.path.exists(cb_path):
            from catboost import CatBoostClassifier

            cb = CatBoostClassifier()
            cb.load_model(cb_path)
            self.cb_reranker = cb

        # Optional lightweight Cross-Encoder for ambiguous pairs (0.35 <= P <= 0.80)
        self.cross_encoder = None
        ce_name = os.environ.get("PRODUCTMATCH_CROSS_ENCODER", "").strip()
        if ce_name:
            try:
                from sentence_transformers import CrossEncoder
                self.cross_encoder = CrossEncoder(ce_name, device=self.device)
            except Exception as e:
                print(f"[CrossEncoder] Disabled ({ce_name}): {e}")

        # Optional Stage 3 optimized ensembles (same SigLIP2+E5 backbone):
        # v3_opt (81-feat, clean F1=0.9240) + v6 (96-feat, no_img F1=0.8667, ABO 0% FP, ProMaPen AP=0.9432)
        self.opt_models: list = []
        self.opt_cfg: dict | None = None
        self.opt_tfidf = None
        opt_dir = os.environ.get("PRODUCTMATCH_OPT_DIR", "models/productmatch_optimized_v3").strip()
        self.opt_models, self.opt_cfg, self.opt_tfidf = self._load_opt_bundle(opt_dir)
        v6_dir = os.environ.get("PRODUCTMATCH_V6_DIR", "models/productmatch_v6_identity_84k").strip()
        self.v6_models, self.v6_cfg, self.v6_tfidf = (
            self._load_opt_bundle(v6_dir) if (v6_dir and v6_dir != opt_dir) else ([], None, None)
        )

    def _load_opt_bundle(self, opt_dir: str) -> tuple[list, dict | None, object | None]:
        opt_cfg_path = os.path.join(opt_dir, "system_config.json")
        if not (opt_dir and os.path.isfile(opt_cfg_path)):
            return [], None, None
        try:
            with open(opt_cfg_path, "r", encoding="utf-8") as f:
                opt_cfg = json.load(f)
            if opt_cfg.get("img_model_name") != self.cfg.get("img_model_name") or opt_cfg.get("txt_model_name") != self.cfg.get("txt_model_name"):
                return [], None, None
            loaded = []
            for entry in opt_cfg.get("stage3_models", []):
                if "lgb" in entry and os.path.isfile(os.path.join(opt_dir, entry["lgb"])):
                    loaded.append(("lgb", load_lgb_booster(os.path.join(opt_dir, entry["lgb"]))))
                if "cat" in entry and os.path.isfile(os.path.join(opt_dir, entry["cat"])):
                    from catboost import CatBoostClassifier
                    cb_m = CatBoostClassifier()
                    cb_m.load_model(os.path.join(opt_dir, entry["cat"]))
                    loaded.append(("cat", cb_m))
                if "xgb" in entry and os.path.isfile(os.path.join(opt_dir, entry["xgb"])):
                    try:
                        import xgboost as xgb
                        xb_m = xgb.Booster()
                        xb_m.load_model(os.path.join(opt_dir, entry["xgb"]))
                        loaded.append(("xgb", xb_m))
                    except ImportError:
                        pass
            if not loaded:
                return [], None, None
            tf_p = os.path.join(opt_dir, "tfidf_vectorizers.joblib")
            tf = joblib.load(tf_p) if os.path.isfile(tf_p) else self.tfidf_vecs
            return loaded, opt_cfg, tf
        except Exception as e:
            print(f"[OptBundle] Disabled ({opt_dir}): {e}")
            return [], None, None

    def _score_optimized(
        self,
        cand_list: list[int],
        q_img_emb: np.ndarray | None,
        q_txt_emb: np.ndarray | None,
        q_phash: str | None,
        norm_title: str,
        has_img: bool,
        has_txt: bool,
        use_v6: bool = False,
    ) -> np.ndarray | None:
        models = self.v6_models if (use_v6 and self.v6_models) else self.opt_models
        cfg = self.v6_cfg if (use_v6 and self.v6_cfg) else self.opt_cfg
        tfidf = self.v6_tfidf if (use_v6 and self.v6_tfidf) else self.opt_tfidf
        if not models or not cfg or not cand_list:
            return None
        from scipy.sparse import hstack as sp_hstack
        from sklearn.preprocessing import normalize as sk_norm
        from src.stage0_data.attr_extractor import extract_attributes_df
        from src.stage2_retrieval.candidate_gen import build_multimodal_embeddings, generate_candidates_with_context
        from src.stage2_retrieval.query_expansion import alpha_query_expansion
        from src.stage3_rerank.feat_eng import FEAT_COLS, build_features_df
        from src.stage3_rerank.modality_dropout import get_modality_cols

        dim = int(self.cfg["emb_dim"])
        n_sub = 1 + len(cand_list)
        E_img_raw = np.zeros((n_sub, dim), dtype=np.float32)
        E_txt_raw = np.zeros((n_sub, dim), dtype=np.float32)
        if has_img and q_img_emb is not None:
            E_img_raw[0] = q_img_emb[0]
        if has_txt and q_txt_emb is not None:
            E_txt_raw[0] = q_txt_emb[0]
        E_img_raw[1:] = self.gallery_img_emb[cand_list]
        E_txt_raw[1:] = self.gallery_txt_emb[cand_list]

        phash_sub = [q_phash or ""] + [
            str(x) if pd.notna(x) else "" for x in self.gallery_df["image_phash"].iloc[cand_list].tolist()
        ]
        titles_sub = [norm_title] + [
            normalize_search_text(t) if pd.notna(t) else ""
            for t in self.gallery_df["title"].iloc[cand_list].tolist()
        ]
        df_sub = pd.DataFrame({"title": titles_sub, "image_phash": phash_sub})
        attrs_sub = extract_attributes_df(df_sub).to_dict(orient="records")

        texts_low = [t.lower().strip() for t in titles_sub]
        x_w = sk_norm(tfidf["word"].transform(texts_low), norm="l2", axis=1).astype("float32")
        x_c = sk_norm(tfidf["char"].transform(texts_low), norm="l2", axis=1).astype("float32")
        x_all = sk_norm(sp_hstack([x_w, x_c], format="csr"), norm="l2", axis=1).astype("float32")

        s2 = cfg.get("stage2", {})
        E_img_qe = alpha_query_expansion(E_img_raw, k=min(s2.get("qe_k", 3), n_sub - 1), alpha=s2.get("qe_alpha", 3.0), tau_qe=s2.get("qe_tau", 0.75))
        E_txt_qe = alpha_query_expansion(E_txt_raw, k=min(s2.get("qe_k", 3), n_sub - 1), alpha=s2.get("qe_alpha", 3.0), tau_qe=s2.get("qe_tau", 0.75))
        E_mm_raw = build_multimodal_embeddings(E_img_raw, E_txt_raw)
        E_mm_qe = alpha_query_expansion(E_mm_raw, k=min(s2.get("qe_mm_k", 4), n_sub - 1), alpha=s2.get("qe_alpha", 3.0), tau_qe=s2.get("qe_mm_tau", 0.70))

        # Local candidate graph context for u <-> v ranks, gaps, CSLS, and 2nd-order shared neighbors
        k_loc = min(n_sub - 1, 50)
        _, ctx = generate_candidates_with_context(
            E_img_qe, E_txt_qe, x_all, phash_sub,
            K_img=k_loc, K_txt=k_loc, K_tfidf=min(k_loc, 35), K_mm=k_loc, E_mm=E_mm_qe,
            max_hamming=int(s2.get("phash_max_hamming", 4)),
        )
        pairs = [(0, i + 1) for i in range(len(cand_list))]
        feats = build_features_df(
            pairs, E_img_qe, E_txt_qe, x_all, phash_sub, attrs_sub,
            E_img_raw=E_img_raw, E_txt_raw=E_txt_raw, E_mm=E_mm_qe,
            X_word=x_w, X_char=x_c, retrieval_ctx=ctx,
        )
        fcols = cfg.get("stage3_feature_cols", FEAT_COLS)
        X = feats[fcols].copy()
        img_cols, txt_cols = get_modality_cols(fcols)
        miss_img = np.array([not (has_img and bool(self._gallery_has_img[i])) for i in cand_list], dtype=bool)
        miss_txt = np.array([not (has_txt and bool(self._gallery_has_txt[i])) for i in cand_list], dtype=bool)
        if miss_img.any():
            X.loc[miss_img, img_cols] = np.nan
            X.loc[miss_img, "is_img_missing"] = 1.0
        if miss_txt.any():
            X.loc[miss_txt, txt_cols] = np.nan
            X.loc[miss_txt, "is_txt_missing"] = 1.0

        X_arr = X.to_numpy(dtype=np.float32)
        logits = np.zeros(len(X_arr), dtype=np.float64)
        xgb_dm = None
        for kind, m in models:
            if kind == "lgb":
                p = np.asarray(m.predict(X_arr), dtype=np.float64)
            elif kind == "xgb":
                if xgb_dm is None:
                    import xgboost as xgb
                    xgb_dm = xgb.DMatrix(X_arr)
                p = np.asarray(m.predict(xgb_dm), dtype=np.float64)
            else:
                p = np.asarray(m.predict_proba(X_arr)[:, 1], dtype=np.float64)
            p = np.clip(p, 1e-6, 1.0 - 1e-6)
            logits += np.log(p / (1.0 - p))
        logits /= len(models)
        return 1.0 / (1.0 + np.exp(-logits))

    def _hamming_hex(self, h1: str, h2: str) -> int:
        try:
            return (int(h1, 16) ^ int(h2, 16)).bit_count()
        except Exception:
            return 64

    def _db_conn(self) -> sqlite3.Connection:
        os.makedirs(os.path.dirname(os.path.abspath(self.state_db_path)), exist_ok=True)
        conn = sqlite3.connect(self.state_db_path, timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_state_db(self):
        with self._db_conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS wal_events (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    ts REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS must_not_link (
                    query_id TEXT NOT NULL,
                    candidate_id TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    seq_id INTEGER NOT NULL DEFAULT 0,
                    ts REAL NOT NULL,
                    PRIMARY KEY (query_id, candidate_id)
                );
                CREATE TABLE IF NOT EXISTS shadow_skus (
                    posting_id TEXT PRIMARY KEY,
                    seq_id INTEGER NOT NULL DEFAULT 0,
                    version INTEGER NOT NULL DEFAULT 1,
                    title TEXT NOT NULL,
                    title_normalized TEXT NOT NULL,
                    brand TEXT,
                    attrs_json TEXT NOT NULL,
                    phash TEXT NOT NULL DEFAULT '',
                    img_emb BLOB,
                    txt_emb BLOB,
                    has_img INTEGER NOT NULL DEFAULT 0,
                    has_txt INTEGER NOT NULL DEFAULT 0,
                    ts REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS snapshot_manifest (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    current_version INTEGER NOT NULL DEFAULT 0,
                    last_seq_id INTEGER NOT NULL DEFAULT 0,
                    count INTEGER NOT NULL DEFAULT 0,
                    index_mode TEXT NOT NULL DEFAULT 'flat',
                    updated_at REAL NOT NULL
                );
                """
            )
            row = conn.execute("SELECT current_version, last_seq_id FROM snapshot_manifest WHERE id=1").fetchone()
            if row:
                self.shadow_version, self.last_seq_id = int(row[0]), int(row[1])
            else:
                mx = conn.execute("SELECT COALESCE(MAX(seq_id), 0) FROM wal_events").fetchone()[0]
                self.last_seq_id = int(mx or 0)

    def _append_wal(self, conn: sqlite3.Connection, event_type: str, version: int, payload: dict) -> int:
        ts = round(time.time(), 3)
        cur = conn.execute(
            "INSERT INTO wal_events(event_type, version, payload_json, ts) VALUES (?, ?, ?, ?)",
            (event_type, int(version), json.dumps(payload, ensure_ascii=False), ts),
        )
        seq_id = int(cur.lastrowid)
        self.last_seq_id = seq_id
        if self.shadow_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.shadow_path)), exist_ok=True)
            ev = {"seq_id": seq_id, "version": int(version), "event_type": event_type, "ts": ts, **payload}
            with open(self.shadow_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        return seq_id

    def _load_feedback_pairs(self) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
        reject_pairs: set[tuple[str, str]] = set()
        match_pairs: set[tuple[str, str]] = set()
        def _apply(qid, cid, dec):
            pair = (str(qid), str(cid))
            if dec == "reject":
                reject_pairs.add(pair)
                match_pairs.discard(pair)
            elif dec == "match":
                match_pairs.add(pair)
                reject_pairs.discard(pair)
        if self.feedback_path and os.path.isfile(self.feedback_path):
            with open(self.feedback_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        _apply(rec["query_id"], rec["candidate_id"], rec.get("decision"))
                    except Exception:
                        continue
        if getattr(self, "state_db_path", None) and os.path.isfile(self.state_db_path):
            with self._db_conn() as conn:
                for qid, cid, dec in conn.execute("SELECT query_id, candidate_id, decision FROM must_not_link ORDER BY seq_id ASC"):
                    _apply(qid, cid, dec)
        return reject_pairs, match_pairs

    def _load_must_not_link(self) -> set[tuple[str, str]]:
        return self._load_feedback_pairs()[0]

    def _load_must_link(self) -> set[tuple[str, str]]:
        return self._load_feedback_pairs()[1]

    def record_feedback(self, query_id: str, candidate_id: str, decision: str, reason: str = "") -> dict:
        if decision not in ("match", "reject"):
            raise ValueError("decision must be 'match' or 'reject'")
        qid, cid = str(query_id).strip(), str(candidate_id).strip()
        if not qid or not cid:
            raise ValueError("query_id and candidate_id are required")
        ts = round(time.time(), 3)
        rec = {
            "query_id": qid[:160],
            "candidate_id": cid[:160],
            "decision": decision,
            "reason": str(reason or "").strip()[:300],
            "verified": True,
            "ts": ts,
        }
        if getattr(self, "state_db_path", None):
            with self._db_conn() as conn:
                seq_id = self._append_wal(conn, f"feedback_{decision}", self.shadow_version, rec)
                rec["seq_id"] = seq_id
                conn.execute(
                    """INSERT INTO must_not_link(query_id, candidate_id, decision, reason, seq_id, ts)
                       VALUES (?, ?, ?, ?, ?, ?)
                       ON CONFLICT(query_id, candidate_id) DO UPDATE SET
                         decision=excluded.decision, reason=excluded.reason, seq_id=excluded.seq_id, ts=excluded.ts""",
                    (rec["query_id"], rec["candidate_id"], decision, rec["reason"], seq_id, ts),
                )
        os.makedirs(os.path.dirname(os.path.abspath(self.feedback_path)), exist_ok=True)
        with open(self.feedback_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        pair = (rec["query_id"], rec["candidate_id"])
        if decision == "reject":
            self.must_not_link.add(pair)
            if hasattr(self, "must_link"):
                self.must_link.discard(pair)
        else:
            self.must_not_link.discard(pair)
            if hasattr(self, "must_link"):
                self.must_link.add(pair)
        return rec

    _SHADOW_SET_KEYS = ("tiers", "variant_tiers", "network_tiers", "model_codes", "brands")

    def _deserialize_attrs(self, raw: dict | None) -> dict:
        attrs = dict(raw or {})
        for k in self._SHADOW_SET_KEYS:
            attrs[k] = set(attrs.get(k) or ())
        return attrs

    def _load_shadow(self) -> list[dict]:
        if not getattr(self, "state_db_path", None) or not os.path.isfile(self.state_db_path):
            return []
        cutoff = time.time() - self.shadow_ttl_sec
        items: list[dict] = []
        with self._db_conn() as conn:
            rows = conn.execute(
                """SELECT posting_id, seq_id, version, title, title_normalized, brand, attrs_json,
                          phash, img_emb, txt_emb, has_img, has_txt, ts
                   FROM shadow_skus WHERE ts >= ? ORDER BY seq_id ASC""",
                (cutoff,),
            ).fetchall()
        for r in rows[-self.shadow_max_items :]:
            img_b, txt_b = r[8], r[9]
            items.append({
                "posting_id": str(r[0]),
                "seq_id": int(r[1]),
                "version": int(r[2]),
                "source": "shadow",
                "title": str(r[3]),
                "title_normalized": str(r[4]),
                "brand": r[5],
                "attrs": self._deserialize_attrs(json.loads(r[6]) if r[6] else {}),
                "phash": str(r[7] or ""),
                "img_emb": np.frombuffer(img_b, dtype=np.float32).copy() if img_b else None,
                "txt_emb": np.frombuffer(txt_b, dtype=np.float32).copy() if txt_b else None,
                "has_img": bool(r[10]) and bool(img_b),
                "has_txt": bool(r[11]) and bool(txt_b),
                "has_image": bool(r[10]) and bool(img_b),
                "has_text": bool(r[11]) and bool(txt_b),
                "ts": float(r[12]),
            })
        return items

    def _build_shadow_snapshot(self, version: int, last_seq_id: int) -> dict:
        """Build an immutable versioned FAISS snapshot and atomically swap the 'current' symlink."""
        from src.stage2_retrieval.candidate_gen import build_faiss_index

        snap_root = os.path.abspath(self.snapshot_dir)
        os.makedirs(snap_root, exist_ok=True)
        tmp_dir = os.path.join(snap_root, f".v{version}.tmp")
        ver_dir = os.path.join(snap_root, f"v{version}")
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir)
        os.makedirs(tmp_dir, exist_ok=True)
        index_mode = "flat"
        try:
            import faiss

            for field, flag in (("txt_emb", "has_txt"), ("img_emb", "has_img")):
                sub = [s for s in self._shadow_items if s.get(flag) and s.get(field) is not None]
                if not sub:
                    continue
                E = np.vstack([np.asarray(s[field], dtype=np.float32) for s in sub])
                idx, index_mode = build_faiss_index(E, mode="auto")
                faiss.write_index(idx, os.path.join(tmp_dir, f"{field[:3]}.faiss"))
                with open(os.path.join(tmp_dir, f"{field[:3]}_ids.json"), "w", encoding="utf-8") as f:
                    json.dump([s["posting_id"] for s in sub], f)
        except ImportError:
            index_mode = "none"
        manifest = {
            "current_version": int(version),
            "last_seq_id": int(last_seq_id),
            "count": len(self._shadow_items),
            "index_mode": index_mode,
            "updated_at": round(time.time(), 3),
        }
        with open(os.path.join(tmp_dir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f)
        if os.path.exists(ver_dir):
            shutil.rmtree(ver_dir)
        os.replace(tmp_dir, ver_dir)

        # Atomic symlink swap so concurrent readers never observe a half-written index
        link_tmp = os.path.join(snap_root, ".current.tmp")
        link_cur = os.path.join(snap_root, "current")
        if os.path.lexists(link_tmp):
            try:
                os.unlink(link_tmp)
            except PermissionError:
                os.rmdir(link_tmp)
        os.symlink(f"v{version}", link_tmp, target_is_directory=True)
        try:
            os.replace(link_tmp, link_cur)
        except PermissionError:
            # Windows denies os.replace() onto an existing directory symlink (WinError 5).
            if os.path.lexists(link_cur):
                try:
                    os.unlink(link_cur)
                except PermissionError:
                    os.rmdir(link_cur)
            os.replace(link_tmp, link_cur)

        man_tmp = os.path.join(snap_root, ".manifest.tmp")
        with open(man_tmp, "w", encoding="utf-8") as f:
            json.dump(manifest, f)
        os.replace(man_tmp, os.path.join(snap_root, "manifest.json"))

        # Retain only the 2 newest immutable snapshot versions on disk
        vers = sorted(
            [int(d[1:]) for d in os.listdir(snap_root) if d.startswith("v") and d[1:].isdigit()],
        )
        for old_v in vers[:-2]:
            shutil.rmtree(os.path.join(snap_root, f"v{old_v}"), ignore_errors=True)
        return manifest

    def _prune_shadow(self) -> bool:
        if not self._shadow_items:
            return False
        before = len(self._shadow_items)
        cutoff = time.time() - self.shadow_ttl_sec
        self._shadow_items = [s for s in self._shadow_items if s["ts"] >= cutoff][-self.shadow_max_items :]
        return len(self._shadow_items) != before

    def _prune_sessions(self):
        if not hasattr(self, "_session_shadow"):
            self._session_shadow = OrderedDict()
        cutoff = time.time() - getattr(self, "session_ttl_sec", 3600.0)
        dead = []
        for sid, items in self._session_shadow.items():
            kept = [s for s in items if s["ts"] >= cutoff][-getattr(self, "session_max_items", 50) :]
            if kept:
                self._session_shadow[sid] = kept
            else:
                dead.append(sid)
        for sid in dead:
            self._session_shadow.pop(sid, None)
        max_sess = getattr(self, "session_max_count", 500)
        while len(self._session_shadow) > max_sess:
            self._session_shadow.popitem(last=False)

    @staticmethod
    def _canonical_shadow_key(norm_title: str, phash: str, img_sha256: str) -> str:
        raw = f"{(norm_title or '').strip().lower()}|{phash or img_sha256 or ''}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def _find_duplicate_shadow(self, pool: list[dict], canonical_key: str, q_img_emb: np.ndarray | None, q_txt_emb: np.ndarray | None) -> dict | None:
        for s in pool:
            if s.get("canonical_key") and s["canonical_key"] == canonical_key:
                return s
            if q_txt_emb is not None and s.get("has_image") is False and s.get("txt_emb") is not None:
                if float(np.dot(q_txt_emb, s["txt_emb"])) >= 0.96:
                    return s
            if q_img_emb is not None and s.get("has_image") and s.get("img_emb") is not None:
                if float(np.dot(q_img_emb, s["img_emb"])) >= 0.96:
                    return s
        return None

    def ingest_item(
        self,
        image: Image.Image | None = None,
        title: str = "",
        posting_id: str = "",
        brand: str = "",
        session_id: str = "",
        promote_global: bool = False,
        image_sha256: str = "",
    ) -> dict:
        """Idempotent Hot Tier ingest: isolated per session by default; promote_global writes to global WAL + SQLite + FAISS snapshot."""
        if image is None and (not title or not title.strip()):
            raise ValueError("Phải cung cấp ít nhất hình ảnh hoặc tiêu đề để nạp SKU mới.")
        self._prune_shadow()
        self._prune_sessions()
        has_txt = bool(title and title.strip())
        norm_title = normalize_search_text(title) if has_txt else ""
        q_img_emb, q_phash, has_img = None, "", False
        if image is not None:
            rgb = image.convert("RGB")
            q_phash = str(imagehash.phash(rgb))
            t_img = self.img_tfms(rgb).unsqueeze(0).to(self.device)
            emb = self.img_model.extract(t_img).cpu().numpy()[0].astype(np.float32)
            # Only set has_image=True when real image encoding produced a non-zero vector
            if np.isfinite(emb).all() and float(np.linalg.norm(emb)) > 1e-6:
                q_img_emb = emb
                has_img = True
        q_txt_emb = None
        if has_txt:
            enc = self.tokenizer("query: " + norm_title, truncation=True, max_length=64, return_tensors="pt").to(self.device)
            q_txt_emb = self.txt_model.extract(enc["input_ids"], enc["attention_mask"]).cpu().numpy()[0].astype(np.float32)
        if not has_img and not has_txt:
            raise ValueError("Không thể mã hóa hình ảnh hoặc tiêu đề hợp lệ.")

        sid = str(session_id or "").strip()[:64]
        use_global = bool(promote_global or not sid)
        canon_key = self._canonical_shadow_key(norm_title, q_phash, image_sha256)
        pool = self._shadow_items if use_global else self._session_shadow.get(sid, [])
        dup = self._find_duplicate_shadow(pool, canon_key, q_img_emb, q_txt_emb)
        if dup is not None:
            dup["ts"] = time.time()
            return {
                "posting_id": dup["posting_id"],
                "source": "shadow",
                "scope": "global" if use_global else "session",
                "session_id": sid or None,
                "canonical_key": dup.get("canonical_key", canon_key),
                "deduplicated": True,
                "title": dup["title"],
                "has_img": bool(dup.get("has_image", dup.get("has_img", False))),
                "has_image": bool(dup.get("has_image", dup.get("has_img", False))),
                "has_txt": bool(dup.get("has_text", dup.get("has_txt", False))),
                "has_text": bool(dup.get("has_text", dup.get("has_txt", False))),
                "attributes": self._serialize_attrs(dup["attrs"]),
                "shadow_count": len(self._shadow_items) if use_global else len(pool),
            }

        pid = str(posting_id or "").strip()[:120] or f"shadow_{int(time.time() * 1000)}"
        attrs = parse_attributes_dict(norm_title, explicit_brand=brand or None)
        brand_val = brand.strip() or (", ".join(sorted(attrs.get("brands") or ())) or None)
        title_val = str(title).strip() if has_txt else f"[Image-only SKU {pid}]"
        ts = time.time()
        entry = {
            "posting_id": pid,
            "source": "shadow",
            "scope": "global" if use_global else "session",
            "canonical_key": canon_key,
            "title": title_val,
            "title_normalized": norm_title,
            "brand": brand_val,
            "attrs": attrs,
            "img_emb": q_img_emb,
            "txt_emb": q_txt_emb,
            "phash": q_phash,
            "has_img": has_img,
            "has_image": has_img,
            "has_txt": has_txt,
            "has_text": has_txt,
            "ts": ts,
        }
        if not use_global:
            sess_list = [s for s in self._session_shadow.get(sid, []) if s["posting_id"] != pid]
            sess_list.append(entry)
            self._session_shadow[sid] = sess_list[-getattr(self, "session_max_items", 50) :]
            self._session_shadow.move_to_end(sid)
            self._prune_sessions()
            return {
                "posting_id": pid,
                "source": "shadow",
                "scope": "session",
                "session_id": sid,
                "canonical_key": canon_key,
                "deduplicated": False,
                "title": title_val,
                "has_img": has_img,
                "has_image": has_img,
                "has_txt": has_txt,
                "has_text": has_txt,
                "attributes": self._serialize_attrs(attrs),
                "shadow_count": len(self._session_shadow[sid]),
            }

        attrs_json = json.dumps({k: (sorted(v) if isinstance(v, set) else v) for k, v in attrs.items()}, ensure_ascii=False)
        new_ver = self.shadow_version + 1
        with self._db_conn() as conn:
            seq_id = self._append_wal(conn, "sku_ingest", new_ver, {
                "posting_id": pid,
                "canonical_key": canon_key,
                "title": title_val,
                "brand": brand_val,
                "has_img": has_img,
                "has_image": has_img,
                "has_txt": has_txt,
                "has_text": has_txt,
                "phash": q_phash,
            })
            conn.execute(
                """INSERT INTO shadow_skus(
                       posting_id, seq_id, version, title, title_normalized, brand, attrs_json,
                       phash, img_emb, txt_emb, has_img, has_txt, ts
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(posting_id) DO UPDATE SET
                       seq_id=excluded.seq_id, version=excluded.version, title=excluded.title,
                       title_normalized=excluded.title_normalized, brand=excluded.brand,
                       attrs_json=excluded.attrs_json, phash=excluded.phash,
                       img_emb=excluded.img_emb, txt_emb=excluded.txt_emb,
                       has_img=excluded.has_img, has_txt=excluded.has_txt, ts=excluded.ts""",
                (
                    pid, seq_id, new_ver, title_val, norm_title, brand_val, attrs_json, q_phash,
                    q_img_emb.tobytes() if q_img_emb is not None else None,
                    q_txt_emb.tobytes() if q_txt_emb is not None else None,
                    int(has_img), int(has_txt), ts,
                ),
            )
            conn.execute("DELETE FROM shadow_skus WHERE ts < ?", (ts - self.shadow_ttl_sec,))
        entry["seq_id"] = seq_id
        entry["version"] = new_ver
        self._shadow_items = [s for s in self._shadow_items if s["posting_id"] != pid]
        self._shadow_items.append(entry)
        self._prune_shadow()
        manifest = self._build_shadow_snapshot(new_ver, seq_id)
        with self._db_conn() as conn:
            conn.execute(
                """INSERT INTO snapshot_manifest(id, current_version, last_seq_id, count, index_mode, updated_at)
                   VALUES (1, ?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET
                       current_version=excluded.current_version, last_seq_id=excluded.last_seq_id,
                       count=excluded.count, index_mode=excluded.index_mode, updated_at=excluded.updated_at""",
                (manifest["current_version"], manifest["last_seq_id"], manifest["count"], manifest["index_mode"], manifest["updated_at"]),
            )
        self.shadow_version = new_ver
        return {
            "posting_id": pid,
            "source": "shadow",
            "scope": "global",
            "canonical_key": canon_key,
            "deduplicated": False,
            "seq_id": seq_id,
            "version": new_ver,
            "index_mode": manifest["index_mode"],
            "title": entry["title"],
            "has_img": has_img,
            "has_image": has_img,
            "has_txt": has_txt,
            "has_text": has_txt,
            "attributes": self._serialize_attrs(attrs),
            "shadow_count": len(self._shadow_items),
        }

    def _search_shadow(
        self,
        q_img_emb: np.ndarray | None,
        q_txt_emb: np.ndarray | None,
        q_phash: str | None,
        q_attrs: dict,
        qid_clean: str,
        tau_high: float,
        tau_low: float,
        ident_ok: bool,
        mode: str = "clean",
        session_id: str = "",
    ) -> list[dict]:
        self._prune_shadow()
        self._prune_sessions()
        sid = str(session_id or "").strip()[:64]
        sess_items = self._session_shadow.get(sid, []) if sid else []
        combined = {s["posting_id"]: s for s in self._shadow_items}
        for s in sess_items:
            combined[s["posting_id"]] = s
        hits = []
        for s in combined.values():
            s_has_img = bool(s.get("has_image", s.get("has_img", False))) and s.get("img_emb") is not None
            s_has_txt = bool(s.get("has_text", s.get("has_txt", False))) and s.get("txt_emb") is not None
            # Hard modality gate: never compute image score for text-only shadow items in no_txt mode
            if mode == "no_txt" and not s_has_img:
                continue
            if mode == "no_img" and not s_has_txt:
                continue
            pair_img = (q_img_emb is not None) and s_has_img
            pair_txt = (q_txt_emb is not None) and s_has_txt
            if not pair_img and not pair_txt:
                continue
            s_img = float(np.dot(q_img_emb[0], s["img_emb"])) if pair_img else None
            s_txt = float(np.dot(q_txt_emb[0], s["txt_emb"])) if pair_txt else None
            # Retrieval gate: drop weak shadow items before ranking/display
            if mode == "no_img" and (s_txt is None or s_txt < 0.50):
                continue
            if mode == "no_txt" and (s_img is None or s_img < 0.70):
                continue
            if mode == "clean" and not ((s_img is not None and s_img >= 0.65) or (s_txt is not None and s_txt >= 0.50)):
                continue
            exact_phash = bool(pair_img and q_phash and s.get("phash") and self._hamming_hex(q_phash, s["phash"]) <= 2)
            if pair_img and pair_txt:
                prob = max(0.0, min(1.0, 0.5 * s_img + 0.5 * s_txt))
            else:
                prob = max(0.0, min(1.0, s_img if pair_img else s_txt))
            if exact_phash:
                prob = max(prob, 0.96)
            guard = evaluate_pair_decision(
                q_attrs, s["attrs"], float(prob),
                tau_high=tau_high, tau_low=tau_low,
                must_not_link=(qid_clean, s["posting_id"]) in self.must_not_link,
                identity_ok=True if pair_img else ident_ok,
            )
            # Without full GBDT/graph context, SHADOW cannot auto-match unless ultra-strict image/pHash or approved feedback
            strict_match = bool(exact_phash or (s_has_img and s_img is not None and s_img >= 0.95))
            if guard["decision"] == "MATCH" and not strict_match:
                guard["decision"] = "NEEDS_REVIEW"
                if "SHADOW_CAP_REVIEW" not in guard["reason_codes"]:
                    guard["reason_codes"].append("SHADOW_CAP_REVIEW")
            if (qid_clean, s["posting_id"]) in getattr(self, "must_link", ()):
                guard["decision"] = "MATCH"
                if "APPROVED_FEEDBACK" not in guard["reason_codes"]:
                    guard["reason_codes"].append("APPROVED_FEEDBACK")
            hits.append({
                "posting_id": s["posting_id"],
                "source": "shadow",
                "scope": s.get("scope", "global"),
                "is_shadow": True,
                "has_image": s_has_img,
                "has_text": s_has_txt,
                "category": None,
                "brand": s["brand"],
                "title": s["title"],
                "image": "",
                "label_group": None,
                "match_prob": round(float(prob), 4),
                "s_img": round(s_img, 4) if pair_img else None,
                "s_txt": round(s_txt, 4) if pair_txt else None,
                "s_tfidf": None,
                "num_match": int(guard["num_match"]),
                "num_conflict": int(guard["decision_conflicts"]),
                "decision": guard["decision"],
                "reason_codes": guard["reason_codes"],
                "attr_status": guard["attr_status"],
            })
        return hits

    def _phash_neighbors(self, q_phash: str, max_hamming: int = 4) -> list[int]:
        try:
            q_val = int(q_phash, 16)
        except Exception:
            return []
        return self._phash_mih.query(q_val, max_hamming=max_hamming)

    def search(
        self,
        image: Image.Image | None = None,
        title: str = "",
        top_k: int | None = None,
        tau: float | None = None,
        query_id: str = "",
        debug: bool = False,
        session_id: str = "",
    ):
        if image is None and (not title or not title.strip()):
            raise ValueError("Phải cung cấp ít nhất hình ảnh hoặc tiêu đề sản phẩm.")

        has_img = image is not None
        has_txt = bool(title and title.strip())
        mode = "clean" if (has_img and has_txt) else ("no_img" if has_txt else "no_txt")
        top_k = top_k if top_k is not None else max(int(self.cfg.get("k_top", 50)), 80)
        manual_tau = tau is not None
        if not manual_tau:
            tau = float(self.cfg.get("tau_by_mode", {}).get(mode, self.cfg["best_tau"]))

        q_img_emb, q_phash = None, None
        if has_img:
            rgb = image.convert("RGB")
            q_phash = str(imagehash.phash(rgb))
            tensor_img = self.img_tfms(rgb).unsqueeze(0).to(self.device)
            q_img_emb = self.img_model.extract(tensor_img).cpu().numpy().astype(np.float32)

        q_txt_emb, q_tfidf, q_tfidf_w, q_tfidf_c = None, None, None, None
        norm_title = normalize_search_text(title) if has_txt else ""
        if has_txt:
            enc = self.tokenizer("query: " + norm_title, truncation=True, max_length=64, return_tensors="pt").to(self.device)
            q_txt_emb = self.txt_model.extract(enc["input_ids"], enc["attention_mask"]).cpu().numpy().astype(np.float32)
            if self.has_separate_tfidf:
                q_tfidf_w = self.tfidf_vecs["word"].transform([norm_title]).tocsr()
                q_tfidf_c = self.tfidf_vecs["char"].transform([norm_title]).tocsr()
            else:
                q_tfidf = hstack([
                    self.tfidf_vecs["word"].transform([norm_title]),
                    self.tfidf_vecs["char"].transform([norm_title]),
                ]).tocsr()

        q_attrs = parse_attributes_dict(norm_title if has_txt else "")

        if len(self.gallery_df) == 0:
            return {
                "tau_used": round(float(tau), 3),
                "modalities": {"has_image": has_img, "has_text": has_txt},
                "query_attributes": self._serialize_attrs(q_attrs),
                "matches": [],
                "rejected_hard_negatives": [],
            }

        t_ret0 = time.perf_counter()
        k_eff = min(top_k, len(self.gallery_df))
        cand_indices: set[int] = set()
        img_stats = {"max": np.nan, "mean": np.nan, "std": 1.0}
        txt_stats = {"max": np.nan, "mean": np.nan, "std": 1.0}
        trace = {
            "img_cands": 0,
            "phash_cands": 0,
            "txt_cands": 0,
            "tfidf_cands": 0,
            "variant_cands": 0,
            "union_cands": 0,
            "dropped_missing_modality": 0,
            "scored_cands": 0,
            "unit_variants": [],
            "retrieval_ms": 0.0,
            "rerank_ms": 0.0,
            "opt_ms": 0.0,
        }

        if has_img:
            sims_i, idxs_i = self.idx_img.search(q_img_emb, k_eff)
            i_hits = [i for i in idxs_i[0].tolist() if i >= 0]
            ph_hits = self._phash_neighbors(q_phash, max_hamming=4)
            trace["img_cands"] = len(i_hits)
            trace["phash_cands"] = len(ph_hits)
            cand_indices.update(i_hits)
            cand_indices.update(ph_hits)
            img_stats = {"max": float(sims_i[0, 0]), "mean": float(sims_i[0].mean()), "std": float(sims_i[0].std())}

        if has_txt:
            sims_t, idxs_t = self.idx_txt.search(q_txt_emb, k_eff)
            t_hits = [i for i in idxs_t[0].tolist() if i >= 0]
            trace["txt_cands"] = len(t_hits)
            cand_indices.update(t_hits)
            txt_stats = {"max": float(sims_t[0, 0]), "mean": float(sims_t[0].mean()), "std": float(sims_t[0].std())}

            if self.has_separate_tfidf:
                tfidf_scores = (
                    0.5 * (q_tfidf_w @ self.gallery_tfidf_word.T).toarray()[0]
                    + 0.5 * (q_tfidf_c @ self.gallery_tfidf_char.T).toarray()[0]
                )
            else:
                tfidf_scores = (q_tfidf @ self.gallery_tfidf.T).toarray()[0]
            top_tfidf = np.argpartition(-tfidf_scores, min(k_eff, len(tfidf_scores) - 1))[:k_eff]
            trace["tfidf_cands"] = len(top_tfidf)
            cand_indices.update(top_tfidf.tolist())

            # Supplemental unit-equivalence retrieval (e.g. 0.5kg <-> 500g) without altering rerank inputs
            u_variants = build_unit_query_variants(norm_title)
            trace["unit_variants"] = u_variants
            var_hits: set[int] = set()
            for uv in u_variants:
                enc_v = self.tokenizer("query: " + uv, truncation=True, max_length=64, return_tensors="pt").to(self.device)
                qv_emb = self.txt_model.extract(enc_v["input_ids"], enc_v["attention_mask"]).cpu().numpy().astype(np.float32)
                _, idxs_tv = self.idx_txt.search(qv_emb, min(k_eff, 40))
                var_hits.update(i for i in idxs_tv[0].tolist() if i >= 0)
                if self.has_separate_tfidf:
                    v_scores = (
                        0.5 * (self.tfidf_vecs["word"].transform([uv]) @ self.gallery_tfidf_word.T).toarray()[0]
                        + 0.5 * (self.tfidf_vecs["char"].transform([uv]) @ self.gallery_tfidf_char.T).toarray()[0]
                    )
                else:
                    qv_tf = hstack([self.tfidf_vecs["word"].transform([uv]), self.tfidf_vecs["char"].transform([uv])]).tocsr()
                    v_scores = (qv_tf @ self.gallery_tfidf.T).toarray()[0]
                top_v = np.argpartition(-v_scores, min(40, len(v_scores) - 1))[: min(40, len(v_scores))]
                var_hits.update(top_v.tolist())
            trace["variant_cands"] = len(var_hits)
            cand_indices.update(var_hits)

        trace["union_cands"] = len(cand_indices)
        trace["retrieval_ms"] = round((time.perf_counter() - t_ret0) * 1000.0, 1)
        t_rerank0 = time.perf_counter()
        cand_list = sorted(cand_indices)
        if not cand_list:
            return {
                "mode": mode,
                "tau_used": round(float(tau), 3),
                "tau_mode": "manual" if manual_tau else "auto",
                "query_attributes": self._serialize_attrs(q_attrs),
                "matches": [],
                "needs_review": [],
                "rejected_hard_negatives": [],
                "counts": {"total_matches": 0, "total_needs_review": 0, "total_rejected": 0},
                "trace": trace,
            }

        q_len_global = len(norm_title.split()) if has_txt else 0
        is_short_query = has_txt and (1 <= q_len_global <= 3)
        use_type_in_model = "type_conflict" in self.cfg.get("feature_cols", [])

        rows = []
        meta_info = []
        for idx in cand_list:
            pair_img = has_img and bool(self._gallery_has_img[idx])
            pair_txt = has_txt and bool(self._gallery_has_txt[idx])
            if not pair_img and not pair_txt:
                trace["dropped_missing_modality"] += 1
                continue

            g_row = self.gallery_df.iloc[idx]
            g_attr = self.gallery_attrs[idx]
            pair_mode = "clean" if (pair_img and pair_txt) else ("no_img" if pair_txt else "no_txt")

            s_img = float(np.dot(q_img_emb[0], self.gallery_img_emb[idx])) if pair_img else np.nan
            s_txt = float(np.dot(q_txt_emb[0], self.gallery_txt_emb[idx])) if pair_txt else np.nan
            if pair_txt:
                if self.has_separate_tfidf:
                    s_tfidf_w = float(np.clip(q_tfidf_w.multiply(self.gallery_tfidf_word[idx]).sum(), 0.0, 1.0))
                    s_tfidf_c = float(np.clip(q_tfidf_c.multiply(self.gallery_tfidf_char[idx]).sum(), 0.0, 1.0))
                    s_tfidf = 0.5 * (s_tfidf_w + s_tfidf_c)
                else:
                    s_tfidf = float(q_tfidf.multiply(self.gallery_tfidf[idx]).sum())
                    s_tfidf_w = s_tfidf_c = float(np.clip(s_tfidf * 0.5, 0.0, 1.0))
            else:
                s_tfidf = s_tfidf_w = s_tfidf_c = np.nan
            g_phash = str(g_row["image_phash"]) if "image_phash" in g_row and pd.notna(g_row["image_phash"]) else ""
            h_dist = self._hamming_hex(q_phash, g_phash) if (pair_img and g_phash) else np.nan

            p_stor = compare_num_sets(q_attrs["storage_all"], g_attr["storage_all"])
            p_weig = compare_num_sets(q_attrs["weight_all"], g_attr["weight_all"])
            p_vol = compare_num_sets(q_attrs["volume_all"], g_attr["volume_all"])
            p_pack = compare_num_sets(q_attrs["pack_all"], g_attr["pack_all"])
            q_type = q_attrs.get("product_type")
            g_type = g_attr.get("product_type") or extract_product_type(self._gallery_norm_titles[idx])
            p_type = compare_product_type(q_type, g_type)
            type_conflict = int(p_type == -1)

            tu, tv = q_attrs["tiers"], g_attr["tiers"]
            tier_conflict = int(bool(tu) and bool(tv) and tu != tv)

            cu, cv = q_attrs["model_codes"], g_attr["model_codes"]
            code_jacc = len(cu & cv) / len(cu | cv) if (cu or cv) else 0.0
            code_conflict = int(bool(cu) and bool(cv) and len(cu & cv) == 0)

            # Only enforce type_conflict inside model input (v4) or short-query branch (keeps v3 0.8558 intact)
            tri = [p_stor, p_weig, p_vol, p_pack] + ([p_type] if use_type_in_model else [])
            num_match = sum(x == 1 for x in tri) + int(code_jacc > 0)
            num_conflict = sum(x == -1 for x in tri) + tier_conflict + code_conflict
            q_len_toks, q_tok_cov = query_token_stats(norm_title, self._gallery_norm_titles[idx]) if pair_txt else (0, 0.0)
            out_conflict = num_conflict + (type_conflict if (is_short_query and not use_type_in_model) else 0)

            rows.append({
                "s_img": s_img,
                "s_txt": s_txt,
                # shortcut: reuse fine-tuned s_txt instead of loading a 2nd 1.1 GB frozen E5 model (outside top-12 gain)
                "s_txt_pretrained": s_txt,
                "s_tfidf": s_tfidf,
                "s_tfidf_word": s_tfidf_w,
                "s_tfidf_char": s_tfidf_c,
                "dense_sparse_gap": (s_txt - s_tfidf) if pair_txt else np.nan,
                "phash_dist": h_dist,
                "s_prod": (s_img * s_txt) if (pair_img and pair_txt) else np.nan,
                "s_diff": abs(s_img - s_txt) if (pair_img and pair_txt) else np.nan,
                "img_gap": (img_stats["max"] - s_img) if pair_img else np.nan,
                "img_z": ((s_img - img_stats["mean"]) / (img_stats["std"] + 1e-6)) if pair_img else np.nan,
                "txt_gap": (txt_stats["max"] - s_txt) if pair_txt else np.nan,
                "txt_z": ((s_txt - txt_stats["mean"]) / (txt_stats["std"] + 1e-6)) if pair_txt else np.nan,
                "q_len_tokens": q_len_toks,
                "q_token_coverage": q_tok_cov,
                "phi_storage": p_stor,
                "phi_weight": p_weig,
                "phi_volume": p_vol,
                "phi_pack": p_pack,
                "phi_type": p_type,
                "code_jacc": code_jacc,
                "tier_conflict": tier_conflict,
                "code_conflict": code_conflict,
                "type_conflict": type_conflict,
                "num_match": num_match,
                "num_conflict": num_conflict,
                "is_img_missing": int(not pair_img),
                "is_txt_missing": int(not pair_txt),
            })
            meta_info.append((idx, g_row, pair_mode, pair_img, pair_txt, s_img, s_txt, s_tfidf, num_match, out_conflict, q_tok_cov, s_tfidf_c))

        if not rows:
            return {
                "mode": mode,
                "query_id": query_id,
                "tau_used": round(float(tau), 3),
                "tau_low": round(min(0.40, float(tau)), 3),
                "tau_high": round(float(tau), 3),
                "modalities": {"has_image": has_img, "has_text": has_txt},
                "query_attributes": self._serialize_attrs(q_attrs),
                "matches": [],
                "needs_review": [],
                "rejected_hard_negatives": [],
            }

        feat_df = pd.DataFrame(rows)[self.cfg["feature_cols"]]
        probs = np.asarray(self.reranker.predict(feat_df))
        if self.cb_reranker is not None:
            w_map = self.cfg.get("ensemble_w_lgb_by_mode", {})
            w_vec = np.array([float(w_map.get(m[2], 0.6)) for m in meta_info], dtype=np.float64)
            p_cb = self.cb_reranker.predict_proba(feat_df)[:, 1]
            probs = w_vec * probs + (1.0 - w_vec) * p_cb

        # Blend Stage 3 optimized ensemble: route no_img (text-only) to v6 (0.8667), clean to v3_opt (0.9240)
        if self.opt_models or self.v6_models:
            t_opt0 = time.perf_counter()
            opt_cands = [m[0] for m in meta_info]
            use_v6_now = (mode == "no_img") and bool(self.v6_models)
            p_opt = self._score_optimized(opt_cands, q_img_emb, q_txt_emb, q_phash, norm_title, has_img, has_txt, use_v6=use_v6_now)
            trace["opt_ms"] = round((time.perf_counter() - t_opt0) * 1000.0, 1)
            trace["reranker_used"] = "v6" if use_v6_now else "v3_opt"
            if p_opt is not None:
                probs = p_opt if (mode == "clean" or use_v6_now) else (0.5 * probs + 0.5 * p_opt)
        trace["rerank_ms"] = round((time.perf_counter() - t_rerank0) * 1000.0, 1)

        # Dedicated short-query calibration (<= 3 tokens) without altering >= 4 token Fold-4 scores
        if is_short_query and not use_type_in_model:
            for i_row, m in enumerate(meta_info):
                if m[4]:  # pair_txt
                    cov_i = float(m[10])
                    char_i = float(m[11]) if not np.isnan(m[11]) else 0.0
                    probs[i_row] = 0.50 * probs[i_row] + 0.30 * cov_i + 0.20 * char_i

        # Optional Cross-Encoder re-scoring for ambiguous zone (0.35 <= P <= 0.80)
        if self.cross_encoder is not None and has_txt:
            ambig = [i_row for i_row, p in enumerate(probs) if 0.35 <= p <= 0.80 and meta_info[i_row][4]]
            if ambig:
                ce_pairs = [(norm_title, self._gallery_norm_titles[meta_info[i_row][0]]) for i_row in ambig]
                ce_logits = np.asarray(self.cross_encoder.predict(ce_pairs), dtype=np.float64)
                ce_probs = 1.0 / (1.0 + np.exp(-ce_logits))
                for i_row, cp in zip(ambig, ce_probs):
                    probs[i_row] = 0.5 * probs[i_row] + 0.5 * float(cp)

        tau_map = self.cfg.get("tau_by_mode", {})
        tl_map = getattr(self, "tau_low_by_mode", {"clean": 0.40, "no_img": 0.45, "no_txt": 0.40})
        qid_clean = str(query_id or "").strip() or (f"q:{norm_title.lower()[:100]}" if has_txt else f"img:{q_phash}")
        tau_high_global = float(tau)
        tau_low_global = min(float(tl_map.get(mode, 0.40)), tau_high_global)
        trace["scored_cands"] = len(meta_info)
        ident_global_ok = is_identity_sufficient(q_attrs, has_img=has_img, has_txt=has_txt)
        matches, needs_review, rejected, all_scored = [], [], [], []
        for prob, (idx, g_row, pair_mode, pair_img, pair_txt, s_img, s_txt, s_tfidf, n_match, _, _, _) in zip(probs, meta_info):
            pair_tau = float(tau) if manual_tau else float(tau_map.get(pair_mode, self.cfg["best_tau"]))
            pair_tau_low = min(float(tl_map.get(pair_mode, 0.40)), pair_tau)
            cand_id = str(g_row["posting_id"])
            g_attr = self.gallery_attrs[idx]
            pair_ident_ok = True if pair_img else ident_global_ok
            guard = evaluate_pair_decision(
                q_attrs,
                g_attr,
                float(prob),
                tau_high=pair_tau,
                tau_low=pair_tau_low,
                must_not_link=(qid_clean, cand_id) in self.must_not_link,
                identity_ok=pair_ident_ok,
            )
            if (qid_clean, cand_id) in getattr(self, "must_link", ()):
                guard["decision"] = "MATCH"
                if "APPROVED_FEEDBACK" not in guard["reason_codes"]:
                    guard["reason_codes"].append("APPROVED_FEEDBACK")
            raw_grp = g_row["label_group"] if "label_group" in g_row else None
            grp_val = None if (raw_grp is None or pd.isna(raw_grp)) else (int(raw_grp) if isinstance(raw_grp, (int, np.integer, float)) else str(raw_grp))
            brand_disp = (
                str(g_row["brand"]) if ("brand" in g_row and pd.notna(g_row["brand"]) and str(g_row["brand"]))
                else (", ".join(sorted(g_attr.get("brands") or ())) or None)
            )
            item = {
                "posting_id": cand_id,
                "source": self._gallery_sources[idx],
                "category": str(g_row["category"]) if ("category" in g_row and pd.notna(g_row["category"]) and str(g_row["category"])) else None,
                "brand": brand_disp,
                "title": str(g_row["title"]) if pd.notna(g_row["title"]) else "",
                "image": str(g_row["image"]) if ("image" in g_row and pd.notna(g_row["image"])) else "",
                "label_group": grp_val,
                "match_prob": round(float(prob), 4),
                "s_img": round(s_img, 4) if pair_img else None,
                "s_txt": round(s_txt, 4) if pair_txt else None,
                "s_tfidf": round(s_tfidf, 4) if pair_txt else None,
                "num_match": int(max(n_match, guard["num_match"])),
                "num_conflict": int(guard["decision_conflicts"]),
                "decision": guard["decision"],
                "reason_codes": guard["reason_codes"],
                "attr_status": guard["attr_status"],
            }
            if guard["decision"] == "MATCH":
                matches.append(item)
            elif guard["decision"] in ("NEEDS_REVIEW", "NEEDS_REVIEW_CONFLICT"):
                needs_review.append(item)
            elif guard["decision"] in ("REJECTED_FEEDBACK", "REJECTED_CONFLICT") or prob >= 0.25:
                rejected.append(item)
            all_scored.append(item)

        # Merge Session Hot Tier + Global Shadow Index hits (isolated per session)
        if getattr(self, "_shadow_items", None) or (session_id and getattr(self, "_session_shadow", None)):
            shadow_hits = self._search_shadow(
                q_img_emb, q_txt_emb, q_phash, q_attrs, qid_clean,
                tau_high_global, tau_low_global, ident_global_ok,
                mode=mode, session_id=session_id,
            )
            trace["shadow_cands"] = len(shadow_hits)
            for item in shadow_hits:
                all_scored.append(item)
                if item["decision"] == "MATCH":
                    matches.append(item)
                elif item["decision"] in ("NEEDS_REVIEW", "NEEDS_REVIEW_CONFLICT"):
                    needs_review.append(item)
                elif item["decision"] in ("REJECTED_FEEDBACK", "REJECTED_CONFLICT") or item["match_prob"] >= 0.25:
                    rejected.append(item)

        matches.sort(key=lambda x: x["match_prob"], reverse=True)
        needs_review.sort(key=lambda x: x["match_prob"], reverse=True)
        rejected.sort(key=lambda x: x["match_prob"], reverse=True)
        all_scored.sort(key=lambda x: (x["num_match"], -x["num_conflict"], x["match_prob"]), reverse=True)

        best_prob = max((x["match_prob"] for x in all_scored), default=0.0)
        if matches:
            catalog_status = "IN_CATALOG"
            nearest_suggestions = []
        elif needs_review:
            catalog_status = "NEEDS_REVIEW_ONLY"
            nearest_suggestions = []
        else:
            catalog_status = "OUT_OF_CATALOG"
            nearest_suggestions = all_scored[:3]

        out = {
            "mode": mode,
            "query_id": qid_clean,
            "catalog_status": catalog_status,
            "best_prob": round(float(best_prob), 4),
            "nearest_suggestions": nearest_suggestions,
            "tau_used": round(tau_high_global, 3),
            "tau_mode": "manual" if manual_tau else "auto",
            "tau_low": round(tau_low_global, 3),
            "tau_high": round(tau_high_global, 3),
            "identity_sufficient": ident_global_ok,
            "tfidf_scale_note": "normalized [0,1]" if self.has_separate_tfidf else "legacy Word+Char sum (may exceed 1.0)",
            "modalities": {"has_image": has_img, "has_text": has_txt},
            "query_attributes": self._serialize_attrs(q_attrs),
            "counts": {
                "total_matches": len(matches),
                "total_needs_review": len(needs_review),
                "total_rejected": len(rejected),
            },
            "trace": trace,
            "matches": matches[:20],
            "needs_review": needs_review[:15],
            "rejected_hard_negatives": rejected[:10],
        }
        if debug or os.environ.get("PRODUCTMATCH_QA_DEBUG", "") == "1":
            out["debug"] = {
                "artifact_version": self.opt_cfg.get("version") if self.opt_cfg else "v3_base",
                "feature_schema": len(self.opt_cfg.get("stage3_feature_cols", [])) if self.opt_cfg else len(self.cfg.get("feature_cols", [])),
                "attr_schema_version": PARSER_SCHEMA_VERSION,
                "gallery_count": int(len(self.gallery_df)),
            }
            qa_path = os.environ.get("PRODUCTMATCH_QA_LOG", "data/processed/qa_debug.jsonl")
            try:
                os.makedirs(os.path.dirname(os.path.abspath(qa_path)), exist_ok=True)
                with open(qa_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"input": {"title": title, "has_image": has_img, "tau": tau, "query_id": qid_clean}, "response": out}, ensure_ascii=False) + "\n")
            except Exception:
                pass
        return out

    def _serialize_attrs(self, attrs: dict) -> dict:
        return {
            "product_type": attrs.get("product_type"),
            "brands": sorted(attrs.get("brands") or ()),
            "storage_gb": attrs.get("storage"),
            "ram_gb": attrs.get("ram"),
            "weight_g": attrs.get("weight"),
            "volume_ml": attrs.get("volume"),
            "battery_mah": attrs.get("battery_mah"),
            "units_per_pack": attrs.get("units_per_pack"),
            "pack_count": attrs.get("pack_count") or attrs.get("pack"),
            "unit_weight_g": attrs.get("unit_weight_g"),
            "unit_volume_ml": attrs.get("unit_volume_ml"),
            "variant_tiers": sorted(attrs.get("variant_tiers") or ()),
            "network_tiers": sorted(attrs.get("network_tiers") or ()),
            "tiers": sorted(attrs.get("tiers") or ()),
            "model_codes": sorted(attrs.get("model_codes") or ()),
        }
