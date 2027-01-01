import argparse
import json
import os
import faiss
import imagehash
import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.sparse import hstack, save_npz
from transformers import AutoTokenizer

from models_def import (
    PARSER_SCHEMA_VERSION,
    ShopeeImageNet,
    ShopeeTextNet,
    get_img_transform,
    normalize_search_text,
    parse_attributes_dict,
)


def _ensure_attributes(df: pd.DataFrame, force: bool = False) -> pd.DataFrame:
    attr_cols = (
        "storage", "ram", "weight", "volume", "pack",
        "battery_mah", "units_per_pack", "pack_count", "unit_weight_g", "unit_volume_ml",
        "variant_tiers", "network_tiers", "tiers", "model_codes", "brands", "product_type", "title_normalized",
    )
    if not force and all(c in df.columns for c in attr_cols) and "attr_schema_version" in df.columns:
        if (df["attr_schema_version"] == PARSER_SCHEMA_VERSION).all():
            return df
    out = df.copy()
    titles = out["title"].fillna("").astype(str).tolist()
    brands = out["brand"].tolist() if "brand" in out.columns else [None] * len(out)
    parsed = [
        parse_attributes_dict(t, explicit_brand=eb if pd.notna(eb) else None)
        for t, eb in zip(titles, brands)
    ]
    for k in ("storage", "ram", "weight", "volume", "pack", "battery_mah", "units_per_pack", "pack_count", "unit_weight_g", "unit_volume_ml"):
        out[k] = [p[k] for p in parsed]
    for k in ("storage_all", "ram_all", "weight_all", "volume_all", "pack_all", "battery_mah_all", "units_per_pack_all", "pack_count_all", "unit_weight_g_all", "unit_volume_ml_all"):
        out[k] = ["|".join(str(v) for v in p[k]) for p in parsed]
    for k in ("variant_tiers", "network_tiers", "tiers", "model_codes", "brands"):
        out[k] = ["|".join(sorted(p[k])) for p in parsed]
    out["title_normalized"] = [normalize_search_text(t) for t in titles]
    out["product_type"] = [p["product_type"] or "" for p in parsed]
    out["attr_schema_version"] = PARSER_SCHEMA_VERSION
    return out


def refresh_gallery_attributes(art_dir: str = "models/productmatch_deploy_v3") -> int:
    """Refresh only attribute columns in gallery.parquet (keeps row order, IDs, embeddings untouched)."""
    p = f"{art_dir}/gallery.parquet"
    df = pd.read_parquet(p)
    updated = _ensure_attributes(df, force=True)
    updated.to_parquet(p, index=False)
    print(f"Refreshed {len(updated):,} rows in {p} -> attr_schema_version={PARSER_SCHEMA_VERSION}")
    return len(updated)


def build_gallery_index(
    art_dir: str = "models/productmatch_deploy_v3",
    data_path: str = "models/productmatch_deploy_v3/train_folds.parquet",
    img_dir: str = "data/raw/multimodal-product-matching-challenge/train_images",
    fold: int | None = 4,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open(f"{art_dir}/system_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    df = pd.read_parquet(data_path) if data_path.endswith(".parquet") else pd.read_csv(data_path)
    if fold is not None and "fold" in df.columns:
        gallery_df = df[df["fold"] == fold].reset_index(drop=True)
    else:
        gallery_df = df.reset_index(drop=True)

    if len(gallery_df) == 0:
        raise ValueError("Gallery dataset is empty after filtering.")

    if "posting_id" not in gallery_df.columns:
        gallery_df["posting_id"] = [f"item_{i}" for i in range(len(gallery_df))]
    if "title" not in gallery_df.columns:
        gallery_df["title"] = ""
    gallery_df["title"] = gallery_df["title"].fillna("").astype(str)
    if "image" not in gallery_df.columns:
        gallery_df["image"] = ""
    gallery_df["image"] = gallery_df["image"].fillna("").astype(str)

    gallery_df = _ensure_attributes(gallery_df)
    print(f"Building gallery index for {len(gallery_df)} items on {device}...")

    # 1. Encode Text Gallery with txt_model_fold0.pt
    print("Encoding gallery texts...")
    tokenizer = AutoTokenizer.from_pretrained(cfg["txt_model_name"])
    txt_model = ShopeeTextNet(cfg["txt_model_name"], cfg["emb_dim"]).to(device)
    txt_state = torch.load(f"{art_dir}/txt_model_fold0.pt", map_location=device)
    txt_model.load_state_dict(txt_state, strict=False)
    txt_model.eval()

    txt_embs = []
    titles = ["query: " + t for t in gallery_df["title"].tolist()]
    with torch.inference_mode():
        for i in range(0, len(titles), 128):
            enc = tokenizer(titles[i : i + 128], truncation=True, max_length=64, padding=True, return_tensors="pt").to(device)
            emb = txt_model.extract(enc["input_ids"], enc["attention_mask"]).cpu().numpy()
            txt_embs.append(emb)
            if (i // 128) % 10 == 0:
                print(f"  Text encoded: {min(i + 128, len(titles))}/{len(titles)}")
    gallery_txt_emb = np.vstack(txt_embs).astype(np.float32)
    np.save(f"{art_dir}/gallery_txt_emb.npy", gallery_txt_emb)

    idx_txt = faiss.IndexFlatIP(cfg["emb_dim"])
    idx_txt.add(gallery_txt_emb)
    faiss.write_index(idx_txt, f"{art_dir}/gallery_txt.faiss")

    # 2. Encode TF-IDF Gallery
    print("Building TF-IDF matrix...")
    vecs = joblib.load(f"{art_dir}/tfidf_vectorizers.joblib")
    tfidf_mat = hstack([vecs["word"].transform(gallery_df["title"]), vecs["char"].transform(gallery_df["title"])]).tocsr()
    save_npz(f"{art_dir}/gallery_tfidf.npz", tfidf_mat)

    # 3. Encode Image Gallery (gracefully handle missing/corrupt images)
    need_phash = "image_phash" not in gallery_df.columns
    computed_phashes = [] if need_phash else None

    if os.path.exists(img_dir):
        print("Encoding gallery images...")
        img_tfms = get_img_transform(
            cfg["img_model_name"],
            cfg["img_size"],
            cfg.get("img_norm_mean"),
            cfg.get("img_norm_std"),
        )
        img_model = ShopeeImageNet(cfg["img_model_name"], cfg["emb_dim"]).to(device)
        img_state = torch.load(f"{art_dir}/img_model_fold0.pt", map_location=device)
        img_model.load_state_dict(img_state, strict=False)
        img_model.eval()

        gallery_img_emb = np.zeros((len(gallery_df), cfg["emb_dim"]), dtype=np.float32)
        missing_or_corrupt = 0
        batch_imgs, batch_indices = [], []

        def _flush_batch():
            if not batch_imgs:
                return
            tensor = torch.stack(batch_imgs).to(device)
            vecs_out = img_model.extract(tensor).cpu().numpy().astype(np.float32)
            for idx_pos, vec in zip(batch_indices, vecs_out):
                gallery_img_emb[idx_pos] = vec
            batch_imgs.clear()
            batch_indices.clear()

        with torch.inference_mode():
            for i, fn in enumerate(gallery_df["image"].tolist()):
                p = os.path.join(img_dir, fn) if fn else ""
                if p and os.path.exists(p):
                    try:
                        rgb = Image.open(p).convert("RGB")
                        if need_phash:
                            computed_phashes.append(str(imagehash.phash(rgb)))
                        batch_imgs.append(img_tfms(rgb))
                        batch_indices.append(i)
                    except Exception:
                        missing_or_corrupt += 1
                        if need_phash:
                            computed_phashes.append("")
                else:
                    missing_or_corrupt += 1
                    if need_phash:
                        computed_phashes.append("")

                if len(batch_imgs) == 64:
                    _flush_batch()
                if (i + 1) % 1280 == 0:
                    print(f"  Image encoded: {i + 1}/{len(gallery_df)}")
            _flush_batch()

        if missing_or_corrupt:
            print(f"  Warning: {missing_or_corrupt} missing/corrupt images zero-filled.")
    else:
        print("IMG_DIR not found, falling back to precomputed oof_img_emb or zero vectors...")
        oof_path = f"{art_dir}/oof_img_emb.npy"
        if os.path.exists(oof_path):
            full_oof_img = np.load(oof_path)
            if fold is not None and "fold" in df.columns and len(full_oof_img) == len(df):
                gallery_img_emb = full_oof_img[(df["fold"] == fold).values].astype(np.float32)
            elif len(full_oof_img) == len(gallery_df):
                gallery_img_emb = full_oof_img.astype(np.float32)
            else:
                gallery_img_emb = np.zeros((len(gallery_df), cfg["emb_dim"]), dtype=np.float32)
        else:
            gallery_img_emb = np.zeros((len(gallery_df), cfg["emb_dim"]), dtype=np.float32)
        if need_phash:
            computed_phashes = [""] * len(gallery_df)

    if need_phash:
        gallery_df["image_phash"] = computed_phashes
    else:
        gallery_df["image_phash"] = gallery_df["image_phash"].fillna("").astype(str)

    gallery_df.to_parquet(f"{art_dir}/gallery.parquet", index=False)
    np.save(f"{art_dir}/gallery_img_emb.npy", gallery_img_emb)
    idx_img = faiss.IndexFlatIP(cfg["emb_dim"])
    idx_img.add(gallery_img_emb)
    faiss.write_index(idx_img, f"{art_dir}/gallery_img.faiss")
    print("Gallery Index built successfully! Total items:", len(gallery_df))


def main():
    parser = argparse.ArgumentParser(description="Build synchronized fold0 FAISS gallery index.")
    parser.add_argument("--art-dir", default="models/productmatch_deploy_v3")
    parser.add_argument("--data-path", default="models/productmatch_deploy_v3/train_folds.parquet")
    parser.add_argument("--img-dir", default="data/raw/multimodal-product-matching-challenge/train_images")
    parser.add_argument("--fold", type=int, default=4, help="Fold filter (-1 for all rows).")
    parser.add_argument("--refresh-attrs-only", action="store_true", help="Refresh gallery.parquet attributes without re-encoding embeddings.")
    args = parser.parse_args()
    if args.refresh_attrs_only:
        refresh_gallery_attributes(args.art_dir)
        return
    build_gallery_index(
        art_dir=args.art_dir,
        data_path=args.data_path,
        img_dir=args.img_dir,
        fold=None if args.fold < 0 else args.fold,
    )


if __name__ == "__main__":
    main()
