import json
import os
import faiss
import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.sparse import hstack, save_npz
from torchvision import transforms
from transformers import AutoTokenizer

from models_def import ShopeeImageNet, ShopeeTextNet

ART_DIR = "models/productmatch_deploy"
IMG_DIR = "data/raw/multimodal-product-matching-challenge/train_images"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    with open(f"{ART_DIR}/system_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    df = pd.read_parquet(f"{ART_DIR}/train_folds.parquet")
    gallery_df = df[df["fold"] == 4].reset_index(drop=True)
    gallery_df.to_parquet(f"{ART_DIR}/gallery.parquet", index=False)
    print(f"Building gallery index for {len(gallery_df)} items on {DEVICE}...")

    # 1. Encode Text Gallery with txt_model_fold0.pt
    print("Encoding gallery texts...")
    tokenizer = AutoTokenizer.from_pretrained(cfg["txt_model_name"])
    txt_model = ShopeeTextNet(cfg["txt_model_name"], cfg["emb_dim"]).to(DEVICE)
    txt_state = torch.load(f"{ART_DIR}/txt_model_fold0.pt", map_location=DEVICE)
    txt_model.load_state_dict(txt_state, strict=False)
    txt_model.eval()

    txt_embs = []
    titles = ["query: " + str(t) for t in gallery_df["title"].values]
    with torch.inference_mode():
        for i in range(0, len(titles), 128):
            enc = tokenizer(titles[i : i + 128], truncation=True, max_length=64, padding=True, return_tensors="pt").to(DEVICE)
            emb = txt_model.extract(enc["input_ids"], enc["attention_mask"]).cpu().numpy()
            txt_embs.append(emb)
            if (i // 128) % 10 == 0:
                print(f"  Text encoded: {min(i + 128, len(titles))}/{len(titles)}")
    gallery_txt_emb = np.vstack(txt_embs).astype(np.float32)
    np.save(f"{ART_DIR}/gallery_txt_emb.npy", gallery_txt_emb)

    idx_txt = faiss.IndexFlatIP(cfg["emb_dim"])
    idx_txt.add(gallery_txt_emb)
    faiss.write_index(idx_txt, f"{ART_DIR}/gallery_txt.faiss")

    # 2. Encode TF-IDF Gallery
    print("Building TF-IDF matrix...")
    vecs = joblib.load(f"{ART_DIR}/tfidf_vectorizers.joblib")
    tfidf_mat = hstack([vecs["word"].transform(gallery_df["title"]), vecs["char"].transform(gallery_df["title"])]).tocsr()
    save_npz(f"{ART_DIR}/gallery_tfidf.npz", tfidf_mat)

    # 3. Encode Image Gallery with img_model_fold0.pt
    if os.path.exists(IMG_DIR):
        print("Encoding gallery images...")
        img_tfms = transforms.Compose([
            transforms.Resize((cfg["img_size"], cfg["img_size"])),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        img_model = ShopeeImageNet(cfg["img_model_name"], cfg["emb_dim"]).to(DEVICE)
        img_state = torch.load(f"{ART_DIR}/img_model_fold0.pt", map_location=DEVICE)
        img_model.load_state_dict(img_state, strict=False)
        img_model.eval()

        img_embs = []
        paths = [f"{IMG_DIR}/{fn}" for fn in gallery_df["image"].values]
        with torch.inference_mode():
            for i in range(0, len(paths), 64):
                imgs = torch.stack([img_tfms(Image.open(p).convert("RGB")) for p in paths[i : i + 64]]).to(DEVICE)
                img_embs.append(img_model.extract(imgs).cpu().numpy())
                if (i // 64) % 20 == 0:
                    print(f"  Image encoded: {min(i + 64, len(paths))}/{len(paths)}")
        gallery_img_emb = np.vstack(img_embs).astype(np.float32)
    else:
        print("IMG_DIR not found, falling back to precomputed oof_img_emb...")
        full_oof_img = np.load(f"{ART_DIR}/oof_img_emb.npy")
        gallery_img_emb = full_oof_img[(df["fold"] == 4).values].astype(np.float32)

    np.save(f"{ART_DIR}/gallery_img_emb.npy", gallery_img_emb)
    idx_img = faiss.IndexFlatIP(cfg["emb_dim"])
    idx_img.add(gallery_img_emb)
    faiss.write_index(idx_img, f"{ART_DIR}/gallery_img.faiss")
    print("Gallery Index built successfully! Total items:", len(gallery_df))


if __name__ == "__main__":
    main()
