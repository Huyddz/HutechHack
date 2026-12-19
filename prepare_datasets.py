import html
import re
from pathlib import Path

import numpy as np
import pandas as pd

from models_def import parse_attributes_dict
from src.stage0_data.split import make_folds
from src.stage3_rerank.feat_eng import compare_numeric_attr, jaccard

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_NUM_ATTR_KEYS = ("storage", "weight", "volume", "pack")


def clean_text(val) -> str:
    if val is None or pd.isna(val):
        return ""
    text = html.unescape(str(val))
    text = _HTML_TAG_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def _attach_attrs(df: pd.DataFrame, title_col: str = "title") -> pd.DataFrame:
    out = df.copy()
    parsed = [parse_attributes_dict(t) for t in out[title_col].fillna("").astype(str)]
    for k in _NUM_ATTR_KEYS:
        out[k] = [p[k] for p in parsed]
    out["tiers"] = ["|".join(sorted(p["tiers"])) for p in parsed]
    out["model_codes"] = ["|".join(sorted(p["model_codes"])) for p in parsed]
    return out


def prepare_pricerunner(
    csv_path: Path = Path("data/raw/dataset_huy/pricerunner/processed/products.csv"),
    n_folds: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    out = pd.DataFrame({
        "posting_id": df["posting_id"].astype(str),
        "image": "",
        "image_phash": "",
        "title": df["title"].map(clean_text),
        "label_group": "pr_" + df["label_group"].astype(str),
        "category": df["category"].fillna("").astype(str),
        "source": "pricerunner",
    })
    out["title"] = out["title"].fillna("")
    out = out[out["title"].str.len() > 0].drop_duplicates(subset=["posting_id"]).reset_index(drop=True)
    out["group_size"] = out.groupby("label_group")["label_group"].transform("count").astype(int)
    out = make_folds(out, n_splits=n_folds, seed=seed, group_col="label_group")
    return _attach_attrs(out, "title")


def prepare_combined_text_dataset(
    shopee_parquet: Path = Path("models/productmatch_deploy/train_folds.parquet"),
    pr_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    sh = pd.read_parquet(shopee_parquet)
    sh_norm = pd.DataFrame({
        "posting_id": sh["posting_id"].astype(str),
        "image": sh["image"].fillna("").astype(str),
        "image_phash": sh["image_phash"].fillna("").astype(str),
        "title": sh["title"].map(clean_text),
        "label_group": "sh_" + sh["label_group"].astype(str),
        "category": "",
        "source": "shopee",
        "fold": sh["fold"].astype(int),
    })
    sh_norm["group_size"] = sh_norm.groupby("label_group")["label_group"].transform("count").astype(int)
    sh_norm = _attach_attrs(sh_norm, "title")

    if pr_df is None:
        return sh_norm
    combined = pd.concat([sh_norm, pr_df], ignore_index=True)
    return combined


def prepare_promapen_pairs(
    csv_path: Path,
    base_dir: Path = Path("data/raw/dataset_huy/promapen"),
    has_local_paths: bool = False,
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    title1 = df["name1"].map(clean_text).tolist()
    title2 = df["name2"].map(clean_text).tolist()
    spec1 = df["specification_text1"].map(clean_text).tolist() if "specification_text1" in df.columns else [""] * len(df)
    spec2 = df["specification_text2"].map(clean_text).tolist() if "specification_text2" in df.columns else [""] * len(df)

    a1_list = [parse_attributes_dict(f"{t} {s}") for t, s in zip(title1, spec1)]
    a2_list = [parse_attributes_dict(f"{t} {s}") for t, s in zip(title2, spec2)]

    phi_cols = {f"phi_{k}": [] for k in _NUM_ATTR_KEYS}
    code_jacc, tier_conf, code_conf, num_match, num_conf = [], [], [], [], []
    for a1, a2 in zip(a1_list, a2_list):
        tri = []
        for k in _NUM_ATTR_KEYS:
            val = compare_numeric_attr(a1[k], a2[k])
            phi_cols[f"phi_{k}"].append(val)
            tri.append(val)
        tc = int(bool(a1["tiers"]) and bool(a2["tiers"]) and a1["tiers"] != a2["tiers"])
        cj = jaccard(a1["model_codes"], a2["model_codes"])
        cc = int(bool(a1["model_codes"]) and bool(a2["model_codes"]) and cj == 0.0)
        tier_conf.append(tc)
        code_jacc.append(cj)
        code_conf.append(cc)
        num_match.append(sum(x == 1 for x in tri) + int(cj > 0))
        num_conf.append(sum(x == -1 for x in tri) + tc + cc)

    img_p1 = df["image_path1"].fillna("").astype(str).tolist() if (has_local_paths and "image_path1" in df.columns) else [""] * len(df)
    img_p2 = df["image_path2"].fillna("").astype(str).tolist() if (has_local_paths and "image_path2" in df.columns) else [""] * len(df)
    exists1 = [bool(p and (base_dir / p).exists()) for p in img_p1]
    exists2 = [bool(p and (base_dir / p).exists()) for p in img_p2]

    out = pd.DataFrame({
        "id1": df["id1"].astype(str),
        "id2": df["id2"].astype(str),
        "title1": title1,
        "title2": title2,
        "spec1": spec1,
        "spec2": spec2,
        "category": df["category"].fillna("").astype(str),
        "match_type": df["match_type"].fillna("").astype(str),
        "label": df["match"].astype("int8"),
        "price1": pd.to_numeric(df["price1"], errors="coerce"),
        "price2": pd.to_numeric(df["price2"], errors="coerce"),
        "image_path1": img_p1,
        "image_path2": img_p2,
        "has_local_img1": exists1,
        "has_local_img2": exists2,
        **phi_cols,
        "code_jacc": code_jacc,
        "tier_conflict": tier_conf,
        "code_conflict": code_conf,
        "num_match": num_match,
        "num_conflict": num_conf,
    })
    return out


def prepare_abo_pairs(
    split: str,
    abo_dir: Path = Path("data/raw/dataset_nam/abo-matching"),
) -> pd.DataFrame:
    """Join ABO precomputed SigLIP2 embeddings with pairs and tri-state attributes."""
    pairs = pd.read_parquet(abo_dir / f"pairs-{split}.parquet")
    img_emb_df = pd.read_parquet(abo_dir / f"image-embeddings-{split}.parquet")
    txt_emb_df = pd.read_parquet(abo_dir / f"text-embeddings-{split}.parquet")

    img_map = {
        (r.item_id, r.image_id): np.asarray(r.embedding, dtype=np.float32)
        for r in img_emb_df.itertuples(index=False)
    }
    txt_map = {
        r.item_id: np.asarray(r.embedding, dtype=np.float32)
        for r in txt_emb_df.itertuples(index=False)
    }

    s_img, s_txt = [], []
    phi_cols = {f"phi_{k}": [] for k in _NUM_ATTR_KEYS}
    code_jacc, tier_conf, code_conf, num_match, num_conf = [], [], [], [], []

    left_texts = pairs["left_text"].map(clean_text).tolist()
    right_texts = pairs["right_text"].map(clean_text).tolist()

    for r, lt, rt in zip(pairs.itertuples(index=False), left_texts, right_texts):
        li = img_map.get((r.left_item_id, r.left_image_id))
        ri = img_map.get((r.right_item_id, r.right_image_id))
        ltv = txt_map.get(r.left_item_id)
        rtv = txt_map.get(r.right_item_id)

        s_img.append(float(np.dot(li, ri)) if (li is not None and ri is not None) else np.nan)
        s_txt.append(float(np.dot(ltv, rtv)) if (ltv is not None and rtv is not None) else np.nan)

        a1 = parse_attributes_dict(lt)
        a2 = parse_attributes_dict(rt)
        tri = []
        for k in _NUM_ATTR_KEYS:
            v = compare_numeric_attr(a1[k], a2[k])
            phi_cols[f"phi_{k}"].append(v)
            tri.append(v)
        tc = int(bool(a1["tiers"]) and bool(a2["tiers"]) and a1["tiers"] != a2["tiers"])
        cj = jaccard(a1["model_codes"], a2["model_codes"])
        cc = int(bool(a1["model_codes"]) and bool(a2["model_codes"]) and cj == 0.0)
        tier_conf.append(tc)
        code_jacc.append(cj)
        code_conf.append(cc)
        num_match.append(sum(x == 1 for x in tri) + int(cj > 0))
        num_conf.append(sum(x == -1 for x in tri) + tc + cc)

    s_img_arr = np.asarray(s_img, dtype=np.float32)
    s_txt_arr = np.asarray(s_txt, dtype=np.float32)
    return pd.DataFrame({
        "left_item_id": pairs["left_item_id"].astype(str),
        "right_item_id": pairs["right_item_id"].astype(str),
        "left_text": left_texts,
        "right_text": right_texts,
        "product_type": pairs["product_type"].fillna("").astype(str),
        "hardness": pairs["hardness"].fillna("").astype(str),
        "label": pairs["label"].astype("int8"),
        "s_img": s_img_arr,
        "s_txt": s_txt_arr,
        "s_prod": s_img_arr * s_txt_arr,
        "s_diff": np.abs(s_img_arr - s_txt_arr),
        **phi_cols,
        "code_jacc": code_jacc,
        "tier_conflict": tier_conf,
        "code_conflict": code_conf,
        "num_match": num_match,
        "num_conflict": num_conf,
        "is_img_missing": np.zeros(len(pairs), dtype=np.int8),
        "is_txt_missing": np.zeros(len(pairs), dtype=np.int8),
    })


def prepare_ecommerce_images_manifest(
    root: Path = Path("data/raw/ECOMMERCE_PRODUCT_IMAGES"),
) -> pd.DataFrame:
    rows = []
    for split in ("train", "val", "check"):
        split_dir = root / split
        if not split_dir.exists():
            continue
        for cat_dir in sorted(split_dir.iterdir()):
            if not cat_dir.is_dir():
                continue
            for img_path in sorted(cat_dir.iterdir()):
                if img_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                    rows.append({
                        "image_path": str(img_path),
                        "split": split,
                        "category": cat_dir.name,
                    })
    return pd.DataFrame(rows)


def main():
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    pr_df = prepare_pricerunner()
    pr_path = out_dir / "pricerunner_folds.parquet"
    pr_df.to_parquet(pr_path, index=False)
    print(f"Saved {pr_path}: {len(pr_df)} rows, {pr_df['label_group'].nunique()} groups ({(pr_df['group_size'] >= 2).sum()} rows in groups>=2)")

    combined = prepare_combined_text_dataset(pr_df=pr_df)
    comb_path = out_dir / "combined_text_train.parquet"
    combined.to_parquet(comb_path, index=False)
    print(f"Saved {comb_path}: {len(combined)} rows, {combined['label_group'].nunique()} groups")
    print("  By source:", combined["source"].value_counts().to_dict())

    pm_base = Path("data/raw/dataset_huy/promapen")
    pm_tr = prepare_promapen_pairs(pm_base / "raw/promapen-train_data.csv", base_dir=pm_base, has_local_paths=False)
    pm_tr_path = out_dir / "promapen_train_pairs.parquet"
    pm_tr.to_parquet(pm_tr_path, index=False)
    print(f"Saved {pm_tr_path}: {len(pm_tr)} pairs, labels={pm_tr['label'].value_counts().to_dict()}")

    pm_te = prepare_promapen_pairs(pm_base / "processed/test.csv", base_dir=pm_base, has_local_paths=True)
    pm_te_path = out_dir / "promapen_test_pairs.parquet"
    pm_te.to_parquet(pm_te_path, index=False)
    print(f"Saved {pm_te_path}: {len(pm_te)} pairs, local_img_both={(pm_te['has_local_img1'] & pm_te['has_local_img2']).sum()}/{len(pm_te)}")

    abo_dir = Path("data/raw/dataset_nam/abo-matching")
    if abo_dir.exists():
        for sp in ("train", "test"):
            abo_df = prepare_abo_pairs(sp, abo_dir=abo_dir)
            abo_path = out_dir / f"abo_{sp}_pairs.parquet"
            abo_df.to_parquet(abo_path, index=False)
            print(f"Saved {abo_path}: {len(abo_df)} pairs, labels={abo_df['label'].value_counts().to_dict()}, img_nan={int(abo_df['s_img'].isna().sum())}")

    epi_dir = Path("data/raw/ECOMMERCE_PRODUCT_IMAGES")
    if epi_dir.exists():
        epi_df = prepare_ecommerce_images_manifest(root=epi_dir)
        epi_path = out_dir / "ecommerce_images_manifest.parquet"
        epi_df.to_parquet(epi_path, index=False)
        print(f"Saved {epi_path}: {len(epi_df)} images, splits={epi_df['split'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
