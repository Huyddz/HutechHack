import json
import os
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
    ShopeeImageNet,
    ShopeeTextNet,
    compare_num_sets,
    compare_product_type,
    extract_product_type,
    get_img_transform,
    normalize_search_text,
    parse_attributes_dict,
    query_token_stats,
)
from src.stage2_retrieval.candidate_gen import MultiIndexHash64


_BYTE_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class ProductMatchEngine:
    def __init__(self, art_dir: str = "models/productmatch_deploy_v3"):
        self.art_dir = art_dir
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        with open(f"{art_dir}/system_config.json", "r", encoding="utf-8") as f:
            self.cfg = json.load(f)

        self.gallery_df = pd.read_parquet(f"{art_dir}/gallery.parquet")
        self.gallery_img_emb = np.load(f"{art_dir}/gallery_img_emb.npy")
        self.gallery_txt_emb = np.load(f"{art_dir}/gallery_txt_emb.npy")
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
            for c in ("storage_all", "weight_all", "volume_all", "pack_all", "tiers", "model_codes")
        )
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
                    "storage": r.storage if hasattr(r, "storage") else None,
                    "weight": r.weight if hasattr(r, "weight") else None,
                    "volume": r.volume if hasattr(r, "volume") else None,
                    "pack": r.pack if hasattr(r, "pack") else None,
                    "storage_all": _to_floats(r.storage_all),
                    "weight_all": _to_floats(r.weight_all),
                    "volume_all": _to_floats(r.volume_all),
                    "pack_all": _to_floats(r.pack_all),
                    "tiers": _to_strs(r.tiers),
                    "model_codes": _to_strs(r.model_codes),
                    "product_type": (str(r.product_type) if hasattr(r, "product_type") and pd.notna(r.product_type) and str(r.product_type) else None),
                }
                for r in self.gallery_df.itertuples()
            ]
        else:
            # Parse full multi-value numeric sets from titles for v1/v2 backward compatibility
            self.gallery_attrs = [
                parse_attributes_dict(t)
                for t in self.gallery_df["title"].fillna("").astype(str).tolist()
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
        self.feedback_path = os.environ.get("PRODUCTMATCH_FEEDBACK_FILE", "data/processed/feedback.jsonl")
        self.must_not_link = self._load_must_not_link()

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
        self.reranker = lgb.Booster(model_file=f"{art_dir}/lgb_reranker_best.txt")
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

        # Optional Stage 3 optimized ensemble (81-feat LGBM+CatBoost trained on same SigLIP2+E5 backbone)
        self.opt_models: list = []
        self.opt_cfg: dict | None = None
        self.opt_tfidf = None
        opt_dir = os.environ.get("PRODUCTMATCH_OPT_DIR", "models/productmatch_optimized_v3").strip()
        opt_cfg_path = os.path.join(opt_dir, "system_config.json")
        if opt_dir and os.path.isfile(opt_cfg_path):
            try:
                with open(opt_cfg_path, "r", encoding="utf-8") as f:
                    opt_cfg = json.load(f)
                if opt_cfg.get("img_model_name") == self.cfg.get("img_model_name") and opt_cfg.get("txt_model_name") == self.cfg.get("txt_model_name"):
                    loaded = []
                    for entry in opt_cfg.get("stage3_models", []):
                        if "lgb" in entry and os.path.isfile(os.path.join(opt_dir, entry["lgb"])):
                            loaded.append(("lgb", lgb.Booster(model_file=os.path.join(opt_dir, entry["lgb"]))))
                        if "cat" in entry and os.path.isfile(os.path.join(opt_dir, entry["cat"])):
                            from catboost import CatBoostClassifier
                            cb_m = CatBoostClassifier()
                            cb_m.load_model(os.path.join(opt_dir, entry["cat"]))
                            loaded.append(("cat", cb_m))
                    if loaded:
                        self.opt_models = loaded
                        self.opt_cfg = opt_cfg
                        tf_p = os.path.join(opt_dir, "tfidf_vectorizers.joblib")
                        self.opt_tfidf = joblib.load(tf_p) if os.path.isfile(tf_p) else self.tfidf_vecs
            except Exception as e:
                print(f"[OptimizedV3] Disabled ({opt_dir}): {e}")

    def _score_optimized(
        self,
        cand_list: list[int],
        q_img_emb: np.ndarray | None,
        q_txt_emb: np.ndarray | None,
        q_phash: str | None,
        norm_title: str,
        has_img: bool,
        has_txt: bool,
    ) -> np.ndarray | None:
        if not self.opt_models or not self.opt_cfg or not cand_list:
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
        x_w = sk_norm(self.opt_tfidf["word"].transform(texts_low), norm="l2", axis=1).astype("float32")
        x_c = sk_norm(self.opt_tfidf["char"].transform(texts_low), norm="l2", axis=1).astype("float32")
        x_all = sk_norm(sp_hstack([x_w, x_c], format="csr"), norm="l2", axis=1).astype("float32")

        s2 = self.opt_cfg.get("stage2", {})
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
        fcols = self.opt_cfg.get("stage3_feature_cols", FEAT_COLS)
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
        for kind, m in self.opt_models:
            p = np.asarray(m.predict(X_arr) if kind == "lgb" else m.predict_proba(X_arr)[:, 1], dtype=np.float64)
            p = np.clip(p, 1e-6, 1.0 - 1e-6)
            logits += np.log(p / (1.0 - p))
        logits /= len(self.opt_models)
        return 1.0 / (1.0 + np.exp(-logits))

    def _hamming_hex(self, h1: str, h2: str) -> int:
        try:
            return (int(h1, 16) ^ int(h2, 16)).bit_count()
        except Exception:
            return 64

    def _load_must_not_link(self) -> set[tuple[str, str]]:
        pairs: set[tuple[str, str]] = set()
        if not self.feedback_path or not os.path.isfile(self.feedback_path):
            return pairs
        with open(self.feedback_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    pair = (str(rec["query_id"]), str(rec["candidate_id"]))
                    if rec.get("decision") == "reject":
                        pairs.add(pair)
                    elif rec.get("decision") == "match":
                        pairs.discard(pair)
                except Exception:
                    continue
        return pairs

    def record_feedback(self, query_id: str, candidate_id: str, decision: str, reason: str = "") -> dict:
        if decision not in ("match", "reject"):
            raise ValueError("decision must be 'match' or 'reject'")
        qid, cid = str(query_id).strip(), str(candidate_id).strip()
        if not qid or not cid:
            raise ValueError("query_id and candidate_id are required")
        os.makedirs(os.path.dirname(os.path.abspath(self.feedback_path)), exist_ok=True)
        rec = {
            "query_id": qid[:160],
            "candidate_id": cid[:160],
            "decision": decision,
            "reason": str(reason or "").strip()[:300],
            "ts": round(time.time(), 3),
        }
        with open(self.feedback_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        pair = (rec["query_id"], rec["candidate_id"])
        if decision == "reject":
            self.must_not_link.add(pair)
        else:
            self.must_not_link.discard(pair)
        return rec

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

        k_eff = min(top_k, len(self.gallery_df))
        cand_indices: set[int] = set()
        img_stats = {"max": np.nan, "mean": np.nan, "std": 1.0}
        txt_stats = {"max": np.nan, "mean": np.nan, "std": 1.0}

        if has_img:
            sims_i, idxs_i = self.idx_img.search(q_img_emb, k_eff)
            cand_indices.update(i for i in idxs_i[0].tolist() if i >= 0)
            cand_indices.update(self._phash_neighbors(q_phash, max_hamming=4))
            img_stats = {"max": float(sims_i[0, 0]), "mean": float(sims_i[0].mean()), "std": float(sims_i[0].std())}

        if has_txt:
            sims_t, idxs_t = self.idx_txt.search(q_txt_emb, k_eff)
            cand_indices.update(i for i in idxs_t[0].tolist() if i >= 0)
            txt_stats = {"max": float(sims_t[0, 0]), "mean": float(sims_t[0].mean()), "std": float(sims_t[0].std())}

            if self.has_separate_tfidf:
                tfidf_scores = (
                    0.5 * (q_tfidf_w @ self.gallery_tfidf_word.T).toarray()[0]
                    + 0.5 * (q_tfidf_c @ self.gallery_tfidf_char.T).toarray()[0]
                )
            else:
                tfidf_scores = (q_tfidf @ self.gallery_tfidf.T).toarray()[0]
            top_tfidf = np.argpartition(-tfidf_scores, min(k_eff, len(tfidf_scores) - 1))[:k_eff]
            cand_indices.update(top_tfidf.tolist())

        cand_list = sorted(cand_indices)
        if not cand_list:
            return {"query_attributes": self._serialize_attrs(q_attrs), "matches": [], "rejected_hard_negatives": []}

        q_len_global = len(norm_title.split()) if has_txt else 0
        is_short_query = has_txt and (1 <= q_len_global <= 3)
        use_type_in_model = "type_conflict" in self.cfg.get("feature_cols", [])

        rows = []
        meta_info = []
        for idx in cand_list:
            pair_img = has_img and bool(self._gallery_has_img[idx])
            pair_txt = has_txt and bool(self._gallery_has_txt[idx])
            if not pair_img and not pair_txt:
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

        # Blend Stage 3 optimized 81-feat ensemble (SigLIP2+E5) when available
        if self.opt_models:
            opt_cands = [m[0] for m in meta_info]
            p_opt = self._score_optimized(opt_cands, q_img_emb, q_txt_emb, q_phash, norm_title, has_img, has_txt)
            if p_opt is not None:
                probs = p_opt if mode == "clean" else (0.5 * probs + 0.5 * p_opt)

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
        qid_clean = str(query_id or "").strip() or (f"q:{norm_title.lower()[:100]}" if has_txt else f"img:{q_phash}")
        tau_high_global = float(tau)
        tau_low_global = min(0.40, tau_high_global)
        matches, needs_review, rejected = [], [], []
        for prob, (idx, g_row, pair_mode, pair_img, pair_txt, s_img, s_txt, s_tfidf, n_match, n_conf, _, _) in zip(probs, meta_info):
            pair_tau = float(tau) if manual_tau else float(tau_map.get(pair_mode, self.cfg["best_tau"]))
            pair_tau_low = min(0.40, pair_tau)
            cand_id = str(g_row["posting_id"])
            raw_grp = g_row["label_group"] if "label_group" in g_row else None
            grp_val = None if (raw_grp is None or pd.isna(raw_grp)) else (int(raw_grp) if isinstance(raw_grp, (int, np.integer, float)) else str(raw_grp))
            item = {
                "posting_id": cand_id,
                "source": self._gallery_sources[idx],
                "category": str(g_row["category"]) if ("category" in g_row and pd.notna(g_row["category"]) and str(g_row["category"])) else None,
                "brand": str(g_row["brand"]) if ("brand" in g_row and pd.notna(g_row["brand"]) and str(g_row["brand"])) else None,
                "title": str(g_row["title"]) if pd.notna(g_row["title"]) else "",
                "image": str(g_row["image"]) if ("image" in g_row and pd.notna(g_row["image"])) else "",
                "label_group": grp_val,
                "match_prob": round(float(prob), 4),
                "s_img": round(s_img, 4) if pair_img else None,
                "s_txt": round(s_txt, 4) if pair_txt else None,
                "s_tfidf": round(s_tfidf, 4) if pair_txt else None,
                "num_match": int(n_match),
                "num_conflict": int(n_conf),
            }
            if (qid_clean, cand_id) in self.must_not_link:
                item["decision"] = "REJECTED_FEEDBACK"
                rejected.append(item)
            elif prob >= pair_tau and n_conf == 0:
                item["decision"] = "MATCH"
                matches.append(item)
            elif (pair_tau_low <= prob < pair_tau) or (prob >= pair_tau and n_conf >= 1):
                item["decision"] = "NEEDS_REVIEW_CONFLICT" if n_conf >= 1 else "NEEDS_REVIEW"
                needs_review.append(item)
            elif prob >= 0.25 or n_conf >= 1:
                item["decision"] = "REJECTED_CONFLICT" if n_conf > 0 else "REJECTED_LOW_SCORE"
                rejected.append(item)

        matches.sort(key=lambda x: x["match_prob"], reverse=True)
        needs_review.sort(key=lambda x: x["match_prob"], reverse=True)
        rejected.sort(key=lambda x: x["match_prob"], reverse=True)

        return {
            "mode": mode,
            "query_id": qid_clean,
            "tau_used": round(tau_high_global, 3),
            "tau_low": round(tau_low_global, 3),
            "tau_high": round(tau_high_global, 3),
            "modalities": {"has_image": has_img, "has_text": has_txt},
            "query_attributes": self._serialize_attrs(q_attrs),
            "matches": matches[:20],
            "needs_review": needs_review[:15],
            "rejected_hard_negatives": rejected[:10],
        }

    def _serialize_attrs(self, attrs: dict) -> dict:
        return {
            "storage_gb": attrs["storage"],
            "weight_g": attrs["weight"],
            "volume_ml": attrs["volume"],
            "pack_count": attrs["pack"],
            "tiers": sorted(attrs["tiers"]),
            "model_codes": sorted(attrs["model_codes"]),
        }
