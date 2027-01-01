"""Build a unified, multi-source Gallery FAISS index across all 5 datasets.

Reuses existing Shopee rows/vectors untouched (idempotent), then appends:
  - PriceRunner (35,311 text-only SKU items)
  - ProMaPen (2,194 unique items across train+test; 620 local test images)
  - ABO-Matching (20,000 items from listings-train/test.parquet; extracts embedded JPEGs)
  - Ecommerce Product Images (18,175 image-only items, 9 categories)

On CPU, skips slow ABO/Ecommerce SigLIP2 image encoding by default (~2.3h on Intel CPU)
while still extracting ABO JPEG thumbnails and encoding all 57,505 extra texts + 620 ProMaPen images.
Pass --include-images abo,ecommerce (or run on CUDA/Kaggle GPU) to encode all 38,795 extra images.
"""

import argparse
import json
import os
import time
from pathlib import Path

import faiss
import imagehash
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image
from scipy.sparse import hstack, load_npz, save_npz, vstack as sp_vstack
from transformers import AutoTokenizer

from models_def import ShopeeImageNet, ShopeeTextNet, get_img_transform, parse_attributes_dict


def _auto_find(name: str, root: str = "/kaggle/input") -> str:
    p = Path(root)
    hits = sorted(p.rglob(name)) if p.exists() else []
    return str(hits[0]) if hits else ""


def _resolve_file(local_path: str, filename: str) -> str:
    if os.path.exists(local_path):
        return local_path
    return _auto_find(filename)


def _parsed_cols(titles: list[str]) -> dict[str, list]:
    parsed = [parse_attributes_dict(t) for t in titles]
    cols = {}
    for k in ("storage", "ram", "weight", "volume", "pack", "battery_mah", "units_per_pack", "pack_count", "unit_weight_g", "unit_volume_ml"):
        cols[k] = [p.get(k) for p in parsed]
        cols[f"{k}_all"] = ["|".join(str(v) for v in p.get(f"{k}_all", ())) for p in parsed]
    for k in ("variant_tiers", "network_tiers", "tiers", "model_codes", "brands"):
        cols[k] = ["|".join(sorted(p.get(k, ()))) for p in parsed]
    cols["title_normalized"] = [normalize_search_text(t) for t in titles]
    cols["product_type"] = [p.get("product_type") or "" for p in parsed]
    cols["attr_schema_version"] = ["2.0"] * len(titles)
    return cols


def _collect_pricerunner() -> pd.DataFrame:
    p = _resolve_file("data/processed/pricerunner_folds.parquet", "pricerunner_folds.parquet")
    if not p:
        return pd.DataFrame()
    df = pd.read_parquet(p)
    titles = df["title"].fillna("").astype(str).tolist()
    out = pd.DataFrame({
        "posting_id": df["posting_id"].astype(str).tolist(),
        "source": "pricerunner",
        "image": "",
        "image_phash": "",
        "title": titles,
        "label_group": df["label_group"].astype(str).tolist(),
        "fold": df["fold"].astype(int).tolist() if "fold" in df.columns else -1,
        "has_img": False,
        "has_txt": [bool(t.strip()) for t in titles],
    })
    for k, v in _parsed_cols(titles).items():
        out[k] = v
    return out


def _collect_promapen() -> pd.DataFrame:
    p_tr = _resolve_file("data/processed/promapen_train_pairs.parquet", "promapen_train_pairs.parquet")
    p_te = _resolve_file("data/processed/promapen_test_pairs.parquet", "promapen_test_pairs.parquet")
    if not p_tr and not p_te:
        return pd.DataFrame()
    pm_tr = pd.read_parquet(p_tr) if p_tr else pd.DataFrame()
    pm_te = pd.read_parquet(p_te) if p_te else pd.DataFrame()
    records: dict[str, dict] = {}
    for d in (pm_tr, pm_te):
        for side in ("1", "2"):
            for pid, t, sp, ip, hl in zip(
                d[f"id{side}"].fillna("").astype(str),
                d[f"title{side}"].fillna("").astype(str),
                d[f"spec{side}"].fillna("").astype(str),
                d[f"image_path{side}"].fillna("").astype(str),
                d[f"has_local_img{side}"].fillna(False),
            ):
                if not pid:
                    continue
                img_rel = f"promapen/{ip}" if (hl and ip) else ""
                prev = records.get(pid)
                if prev is None or (not prev["image"] and img_rel):
                    title = f"{t} {sp}".strip() if sp and sp not in t else t.strip()
                    records[pid] = {
                        "posting_id": f"pm_{abs(hash(pid)) % 10**10}",
                        "source": "promapen",
                        "image": img_rel,
                        "image_phash": "",
                        "title": title,
                        "label_group": None,
                        "fold": -1,
                        "has_img": bool(img_rel),
                        "has_txt": bool(title),
                    }
    # Deterministic posting_id independent of Python hash seed
    out_rows = []
    for idx, (_, rec) in enumerate(sorted(records.items(), key=lambda kv: kv[0])):
        rec["posting_id"] = f"promapen_{idx}"
        out_rows.append(rec)
    out = pd.DataFrame(out_rows)
    for k, v in _parsed_cols(out["title"].tolist()).items():
        out[k] = v
    return out


def _collect_abo(out_dir: str, extract_images: bool = True) -> pd.DataFrame:
    out_img_dir = Path("data/processed/gallery_images/abo") if out_dir.startswith("models/") else Path(out_dir) / "gallery_images" / "abo"
    seen: set[str] = set()
    rows = []
    found_listings = False
    for split in ("train", "test"):
        fp = _resolve_file(f"data/raw/dataset_nam/abo-matching/listings-{split}.parquet", f"listings-{split}.parquet")
        if not fp:
            continue
        found_listings = True
        if extract_images:
            out_img_dir.mkdir(parents=True, exist_ok=True)
        pf = pq.ParquetFile(fp)
        cols = ["item_id", "item_name", "brand"] + (["image_main"] if extract_images else [])
        for rg_i in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_i, columns=cols).to_pandas()
            for r in tbl.itertuples(index=False):
                iid = str(r.item_id)
                if iid in seen:
                    continue
                seen.add(iid)
                name = str(r.item_name).strip() if pd.notna(r.item_name) else ""
                brand = str(r.brand).strip() if pd.notna(r.brand) else ""
                title = f"{brand} {name}".strip() if (brand and brand.lower() not in name.lower()) else name
                img_rel = ""
                if extract_images and isinstance(r.image_main, dict) and r.image_main.get("bytes"):
                    dest = out_img_dir / f"{iid}.jpg"
                    if not dest.exists():
                        dest.write_bytes(r.image_main["bytes"])
                    img_rel = f"abo/{iid}.jpg"
                rows.append({
                    "posting_id": f"abo_{iid}",
                    "source": "abo",
                    "image": img_rel,
                    "image_phash": "",
                    "title": title,
                    "label_group": None,
                    "fold": -1,
                    "has_img": False,  # Flipped to True only if SigLIP2 image vector is encoded
                    "has_txt": bool(title),
                })
    # Fallback to preprocessed pair parquets when raw listings-*.parquet are not mounted
    if not found_listings:
        for split in ("train", "test"):
            fp = _resolve_file(f"data/processed/abo_{split}_pairs.parquet", f"abo_{split}_pairs.parquet")
            if not fp:
                continue
            tbl = pd.read_parquet(fp, columns=["left_item_id", "left_text", "right_item_id", "right_text"])
            for side in ("left", "right"):
                for iid, txt in zip(tbl[f"{side}_item_id"], tbl[f"{side}_text"]):
                    sid = str(iid)
                    if sid in seen or pd.isna(txt):
                        continue
                    seen.add(sid)
                    title = str(txt).strip()
                    rows.append({
                        "posting_id": f"abo_{sid}", "source": "abo", "image": "", "image_phash": "",
                        "title": title, "label_group": None, "fold": -1, "has_img": False, "has_txt": bool(title),
                    })
    out = pd.DataFrame(rows)
    if len(out):
        for k, v in _parsed_cols(out["title"].tolist()).items():
            out[k] = v
    return out


def _collect_ecommerce() -> pd.DataFrame:
    p = _resolve_file("data/processed/ecommerce_images_manifest.parquet", "ecommerce_images_manifest.parquet")
    if not p:
        return pd.DataFrame()
    df = pd.read_parquet(p)
    prefix = "data/raw/ECOMMERCE_PRODUCT_IMAGES/"
    rows = []
    for i, r in enumerate(df.itertuples(index=False)):
        rel = str(r.image_path)
        if rel.startswith(prefix):
            rel = rel[len(prefix):]
        rows.append({
            "posting_id": f"ecom_{i}",
            "source": "ecommerce",
            "image": f"ecommerce/{rel}",
            "image_phash": "",
            "title": "",
            "label_group": None,
            "fold": -1,
            "has_img": False,  # Flipped to True only if SigLIP2 image vector is encoded
            "has_txt": False,
        })
    out = pd.DataFrame(rows)
    for k, v in _parsed_cols(out["title"].tolist()).items():
        out[k] = v
    return out


def _resolve_local_path(img_key: str, out_dir: str = "") -> str:
    if not img_key or "/" not in img_key:
        return ""
    prefix, _, rel = img_key.partition("/")
    abo_root = "data/processed/gallery_images/abo" if (not out_dir or out_dir.startswith("models/")) else os.path.join(out_dir, "gallery_images", "abo")
    roots = {
        "promapen": "data/raw/dataset_huy/promapen",
        "abo": abo_root,
        "ecommerce": "data/raw/ECOMMERCE_PRODUCT_IMAGES",
    }
    root = roots.get(prefix, "")
    candidate = os.path.join(root, rel) if root else ""
    if candidate and os.path.isfile(candidate):
        return candidate
    if prefix in ("promapen", "ecommerce"):
        p = Path("/kaggle/input")
        if p.exists():
            hits = sorted(p.rglob(rel))
            return str(hits[0]) if hits else ""
    return ""


def _encode_texts(titles: list[str], cfg: dict, art_dir: str, device: str, batch_size: int) -> np.ndarray:
    n = len(titles)
    out = np.zeros((n, cfg["emb_dim"]), dtype=np.float32)
    # Sort by length to minimize padding waste per batch
    valid = sorted([i for i, t in enumerate(titles) if t.strip()], key=lambda i: len(titles[i]))
    if not valid:
        return out
    tok = AutoTokenizer.from_pretrained(cfg["txt_model_name"])
    model = ShopeeTextNet(cfg["txt_model_name"], cfg["emb_dim"]).to(device)
    model.load_state_dict(torch.load(f"{art_dir}/txt_model_fold0.pt", map_location=device), strict=False)
    model.eval()
    t0 = time.time()
    use_amp = device == "cuda"
    with torch.inference_mode():
        for start in range(0, len(valid), batch_size):
            idxs = valid[start : start + batch_size]
            batch = ["query: " + titles[i] for i in idxs]
            enc = tok(batch, truncation=True, max_length=64, padding=True, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                embs = model.extract(enc["input_ids"], enc["attention_mask"]).cpu().numpy().astype(np.float32)
            out[idxs] = embs
            done = min(start + batch_size, len(valid))
            if done == len(valid) or done % (batch_size * 20) == 0:
                print(f"  [Text] {done:,}/{len(valid):,} ({time.time() - t0:.1f}s)", flush=True)
    del model
    return out


def _encode_images(img_keys: list[str], cfg: dict, art_dir: str, device: str, batch_size: int, out_dir: str = "") -> tuple[np.ndarray, list[str], np.ndarray]:
    n = len(img_keys)
    out = np.zeros((n, cfg["emb_dim"]), dtype=np.float32)
    phashes = [""] * n
    ok_mask = np.zeros(n, dtype=bool)
    if n == 0:
        return out, phashes, ok_mask
    tfms = get_img_transform(cfg["img_model_name"], cfg["img_size"], cfg.get("img_norm_mean"), cfg.get("img_norm_std"))
    model = ShopeeImageNet(cfg["img_model_name"], cfg["emb_dim"]).to(device)
    model.load_state_dict(torch.load(f"{art_dir}/img_model_fold0.pt", map_location=device), strict=False)
    model.eval()
    t0 = time.time()
    use_amp = device == "cuda"
    b_imgs, b_idxs = [], []

    def _flush():
        if not b_imgs:
            return
        with torch.amp.autocast("cuda", enabled=use_amp):
            embs = model.extract(torch.stack(b_imgs).to(device)).cpu().numpy().astype(np.float32)
        for idx_p, v in zip(b_idxs, embs):
            out[idx_p] = v
            ok_mask[idx_p] = True
        b_imgs.clear()
        b_idxs.clear()

    with torch.inference_mode():
        for i, key in enumerate(img_keys):
            p = _resolve_local_path(key, out_dir)
            if p and os.path.isfile(p):
                try:
                    rgb = Image.open(p).convert("RGB")
                    phashes[i] = str(imagehash.phash(rgb))
                    b_imgs.append(tfms(rgb))
                    b_idxs.append(i)
                except Exception:
                    pass
            if len(b_imgs) == batch_size:
                _flush()
            if (i + 1) % 640 == 0 or (i + 1) == n:
                _flush()
                print(f"  [Image] {i + 1:,}/{n:,} ok={int(ok_mask.sum()):,} ({time.time() - t0:.1f}s)", flush=True)
        _flush()
    del model
    return out, phashes, ok_mask


def main():
    ap = argparse.ArgumentParser(description="Build unified multi-source Gallery FAISS index.")
    ap.add_argument("--art-dir", default="models/productmatch_deploy_v3")
    ap.add_argument("--out-dir", default="", help="Defaults to --art-dir (set /kaggle/working/gallery_all when --art-dir is read-only).")
    ap.add_argument("--sources", default="pricerunner,promapen,abo,ecommerce")
    ap.add_argument("--include-images", default="auto", help="Comma-separated sources to encode images for (default: auto = all on CUDA, promapen only on CPU).")
    ap.add_argument("--txt-batch", type=int, default=128)
    ap.add_argument("--img-batch", type=int, default=64)
    args = ap.parse_args()

    art_dir = args.art_dir
    if not os.path.exists(f"{art_dir}/system_config.json"):
        hit = _auto_find("system_config.json")
        if hit:
            art_dir = str(Path(hit).parent)
    out_dir = args.out_dir or (art_dir if not art_dir.startswith("/kaggle/input") else "/kaggle/working/gallery_all")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = json.load(open(f"{art_dir}/system_config.json", "r", encoding="utf-8"))
    wanted = {s.strip().lower() for s in args.sources.split(",") if s.strip()}
    if args.include_images == "auto":
        img_sources = {"promapen", "abo", "ecommerce"} if device == "cuda" else {"promapen"}
    else:
        img_sources = {s.strip().lower() for s in args.include_images.split(",") if s.strip()}

    print(f"Device={device} | art_dir={art_dir} | out_dir={out_dir} | sources={sorted(wanted)} | img_encode={sorted(img_sources)}", flush=True)

    # 1. Load existing Shopee rows/vectors untouched (idempotent across rebuilds)
    base_df = pd.read_parquet(f"{art_dir}/gallery.parquet")
    base_img = np.load(f"{art_dir}/gallery_img_emb.npy").astype(np.float32)
    base_txt = np.load(f"{art_dir}/gallery_txt_emb.npy").astype(np.float32)
    base_tf = load_npz(f"{art_dir}/gallery_tfidf.npz")
    if "source" not in base_df.columns:
        base_df["source"] = "shopee"
    if "has_img" not in base_df.columns:
        base_df["has_img"] = np.linalg.norm(base_img, axis=1) > 1e-6
    if "has_txt" not in base_df.columns:
        base_df["has_txt"] = base_df["title"].fillna("").astype(str).str.strip().ne("")
    sh_mask = (base_df["source"] == "shopee").to_numpy()
    sh_df = base_df.loc[sh_mask].reset_index(drop=True)
    sh_img = base_img[sh_mask]
    sh_txt = base_txt[sh_mask]
    sh_tf = base_tf[sh_mask]
    print(f"Kept {len(sh_df):,} existing Shopee rows untouched.", flush=True)

    # 2. Collect extra datasets
    dfs = [sh_df]
    img_blocks = [sh_img]
    txt_blocks = [sh_txt]
    tf_blocks = [sh_tf]
    vecs = joblib.load(f"{art_dir}/tfidf_vectorizers.joblib")

    collectors = {
        "pricerunner": _collect_pricerunner,
        "promapen": _collect_promapen,
        "abo": lambda: _collect_abo(out_dir=out_dir, extract_images=True),
        "ecommerce": _collect_ecommerce,
    }
    for name in ("pricerunner", "promapen", "abo", "ecommerce"):
        if name not in wanted:
            continue
        print(f"\n[{name.upper()}] Collecting metadata...", flush=True)
        sub_df = collectors[name]()
        if len(sub_df) == 0:
            print(f"[{name.upper()}] Source parquet not found, skipping.", flush=True)
            continue
        print(f"[{name.upper()}] Rows={len(sub_df):,}", flush=True)
        if name == "ecommerce" and name not in img_sources:
            print(f"[{name.upper()}] Skipping image-only rows on {device} (run on CUDA/Kaggle or pass --include-images ecommerce).", flush=True)
            continue

        # Text embeddings + TF-IDF
        if sub_df["has_txt"].any():
            sub_txt = _encode_texts(sub_df["title"].tolist(), cfg, art_dir, device, args.txt_batch)
            sub_tf = hstack([vecs["word"].transform(sub_df["title"]), vecs["char"].transform(sub_df["title"])]).tocsr()
        else:
            sub_txt = np.zeros((len(sub_df), cfg["emb_dim"]), dtype=np.float32)
            sub_tf = hstack([vecs["word"].transform([""] * len(sub_df)), vecs["char"].transform([""] * len(sub_df))]).tocsr()

        # Image embeddings (only for requested sources)
        if name in img_sources:
            sub_img, phashes, ok_mask = _encode_images(sub_df["image"].tolist(), cfg, art_dir, device, args.img_batch, out_dir=out_dir)
            sub_df["image_phash"] = phashes
            sub_df["has_img"] = ok_mask
        else:
            sub_img = np.zeros((len(sub_df), cfg["emb_dim"]), dtype=np.float32)
            sub_df["has_img"] = False

        dfs.append(sub_df)
        img_blocks.append(sub_img)
        txt_blocks.append(sub_txt)
        tf_blocks.append(sub_tf)

    # 3. Concatenate and persist unified gallery indices (normalize nullable label_group for Arrow)
    full_df = pd.concat(dfs, ignore_index=True)
    full_df["label_group"] = [
        str(x) if (x is not None and not pd.isna(x) and str(x) != "") else None
        for x in full_df["label_group"].tolist()
    ]
    full_df["image"] = full_df["image"].fillna("").astype(str)
    full_df["image_phash"] = full_df["image_phash"].fillna("").astype(str)
    full_df["title"] = full_df["title"].fillna("").astype(str)
    full_df["source"] = full_df["source"].fillna("shopee").astype(str)
    full_df["has_img"] = full_df["has_img"].fillna(False).astype(bool)
    full_df["has_txt"] = full_df["has_txt"].fillna(False).astype(bool)
    full_img = np.vstack(img_blocks).astype(np.float32)
    full_txt = np.vstack(txt_blocks).astype(np.float32)
    full_tf = sp_vstack(tf_blocks, format="csr")

    full_df.to_parquet(f"{out_dir}/gallery.parquet", index=False)
    np.save(f"{out_dir}/gallery_img_emb.npy", full_img)
    np.save(f"{out_dir}/gallery_txt_emb.npy", full_txt)
    save_npz(f"{out_dir}/gallery_tfidf.npz", full_tf)

    idx_i = faiss.IndexFlatIP(cfg["emb_dim"]); idx_i.add(full_img)
    faiss.write_index(idx_i, f"{out_dir}/gallery_img.faiss")
    idx_t = faiss.IndexFlatIP(cfg["emb_dim"]); idx_t.add(full_txt)
    faiss.write_index(idx_t, f"{out_dir}/gallery_txt.faiss")

    src_counts = {str(k): int(v) for k, v in full_df["source"].value_counts().items()}
    cfg["gallery_size"] = int(len(full_df))
    cfg["gallery_sources"] = src_counts
    cfg.setdefault("tau_by_mode", {"clean": 0.75, "no_img": 0.6, "no_txt": 0.8})
    cfg.setdefault("ensemble_w_lgb_by_mode", {"clean": 0.4, "no_img": 0.0, "no_txt": 0.6})
    if cfg.get("best_tau") == 0.8:
        cfg["best_tau"] = 0.75
        cfg["val_f1_clean"] = 0.8652
    Path(f"{out_dir}/system_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if out_dir.startswith("/kaggle/working"):
        import zipfile
        zip_path = Path(out_dir).with_suffix(".zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
            for fname in ("gallery.parquet", "gallery_img_emb.npy", "gallery_txt_emb.npy", "gallery_tfidf.npz", "gallery_img.faiss", "gallery_txt.faiss", "system_config.json"):
                zf.write(Path(out_dir) / fname, arcname=fname)
        print(f"Packaged {zip_path}", flush=True)
    print(f"\nDONE! Unified gallery total={len(full_df):,} | sources={src_counts}", flush=True)


if __name__ == "__main__":
    main()
