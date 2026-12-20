"""ProductMatch v3 Kaggle GPU training, ensemble reranking & full-gallery builder.

Upgrades over v2:
  1. Set-based numeric attribute matching (reduces false conflicts from multi-value/shipping specs)
  2. Higher-recall retrieval (--k-top 50) + isolated-node fallback (tau_soft) in graph post-processing
  3. Supports ConvNeXt OR SigLIP / SigLIP2 image backbone (--img-model)
  4. Optional EasyOCR text extraction for short/missing-title listings (--use-ocr)
  5. LightGBM + CatBoost ensemble reranker (0.6 LGB + 0.4 CatBoost)
  6. Builds FULL 27,188-item Shopee gallery_* FAISS indices on Kaggle GPU using fold0 models
"""

import argparse
import html
import json
import math
import os
import re
import unicodedata
import zipfile
from pathlib import Path

import faiss
import imagehash
import joblib
import lightgbm as lgb
import networkx as nx
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.sparse import csr_matrix, hstack, save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import AutoModel, AutoTokenizer

FEATURE_COLS = [
    "s_img", "s_txt", "s_tfidf", "phash_dist", "s_prod", "s_diff",
    "img_gap", "img_z", "txt_gap", "txt_z",
    "phi_storage", "phi_weight", "phi_volume", "phi_pack",
    "code_jacc", "tier_conflict", "code_conflict",
    "num_match", "num_conflict", "is_img_missing", "is_txt_missing",
]

UNIT_MAP = {
    "storage": {"tb": 1024.0, "gb": 1.0, "mb": 1.0 / 1024.0},
    "weight": {"kg": 1000.0, "g": 1.0, "gr": 1.0, "gram": 1.0, "mg": 0.001},
    "volume": {"l": 1000.0, "liter": 1000.0, "ml": 1.0},
    "pack": {"pcs": 1.0, "pc": 1.0, "pack": 1.0, "isi": 1.0, "box": 1.0},
}
TIERS = {"pro", "max", "plus", "ultra", "mini", "lite", "air", "se", "5g", "4g"}
UNIT_TOKENS = {u for d in UNIT_MAP.values() for u in d} | {"cm", "mm", "inch"}
_HTML_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_BYTE_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def seed_everything(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def strip_accents(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text)
    s = "".join(c for c in nfd if unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFC", s).replace("đ", "d").replace("Đ", "D")


def clean_text(val) -> str:
    if val is None or pd.isna(val):
        return ""
    return _WS_RE.sub(" ", _HTML_RE.sub(" ", html.unescape(str(val)))).strip()


def parse_attributes_v3(title: str) -> dict:
    """Extract normalized numeric value SETS, tiers (preserving 4g/5g), and SKU/model codes."""
    if not title or not str(title).strip():
        return {
            "storage": None, "weight": None, "volume": None, "pack": None,
            "storage_all": [], "weight_all": [], "volume_all": [], "pack_all": [],
            "tiers": set(), "model_codes": set(),
        }
    clean = re.sub(
        r"(\d+(?:\.\d+)?)(gb|tb|mb|kg|gr|gram|g|ml|l|pcs|pc|pack|isi|box|cm|mm)\b",
        lambda m: m.group(0) if m.group(0) in ("4g", "5g") else f"{m.group(1)} {m.group(2)}",
        strip_accents(str(title)).lower(),
    )
    res = {}
    for k, umap in UNIT_MAP.items():
        m = re.findall(rf"(\d+(?:\.\d+)?)\s*({'|'.join(umap.keys())})\b", clean)
        vals = sorted({round(float(v) * umap[u], 3) for v, u in m})
        res[k] = vals[0] if vals else None
        res[f"{k}_all"] = vals
    tokens = re.findall(r"[a-z0-9\-]+", clean)
    res["tiers"] = {t for t in tokens if t in TIERS}
    res["model_codes"] = {
        t.replace("-", "")
        for t in tokens
        if any(c.isalpha() for c in t) and any(c.isdigit() for c in t)
        and len(t) >= 3 and not any(t.endswith(u) for u in UNIT_TOKENS)
    }
    return res


def compare_num_sets(vals_u, vals_v, tol: float = 0.02) -> int:
    if not vals_u or not vals_v:
        return 0
    for a in vals_u:
        for b in vals_v:
            if abs(a - b) / max(abs(a), abs(b), 1e-9) <= tol:
                return 1
    return -1


def size_bin(n: int) -> int:
    return 0 if n <= 2 else (1 if n <= 5 else (2 if n <= 15 else 3))


def make_folds(df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    out = df.copy().reset_index(drop=True)
    y_bin = out.groupby("label_group")["label_group"].transform("count").map(size_bin).to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    out["fold"] = -1
    for f, (_, val_idx) in enumerate(sgkf.split(out, y_bin, out["label_group"].to_numpy())):
        out.loc[val_idx, "fold"] = f
    return out


class SubCenterArcFace(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, k_sub: int = 3, s: float = 30.0, m: float = 0.4):
        super().__init__()
        self.num_classes, self.k_sub, self.s, self.m = num_classes, k_sub, s, m
        self.weight = nn.Parameter(torch.empty(num_classes * k_sub, in_dim))
        nn.init.xavier_uniform_(self.weight)
        self.cos_m, self.sin_m = math.cos(m), math.sin(m)
        self.th, self.mm = math.cos(math.pi - m), math.sin(math.pi - m) * m

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        x = F.normalize(emb, dim=1)
        w = F.normalize(self.weight, dim=1)
        cosine = (x @ w.t()).view(-1, self.num_classes, self.k_sub).max(dim=2).values.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        sine = torch.sqrt((1.0 - cosine.pow(2)).clamp(min=1e-7))
        phi = torch.where(cosine > self.th, cosine * self.cos_m - sine * self.sin_m, cosine - self.mm)
        one_hot = F.one_hot(labels, num_classes=self.num_classes).to(cosine.dtype)
        return F.cross_entropy((one_hot * phi + (1.0 - one_hot) * cosine) * self.s, labels)


class ImageBackboneNet(nn.Module):
    """Supports both timm models (ConvNeXt, EVA-02) and HuggingFace SigLIP/SigLIP2 vision towers."""

    def __init__(self, model_name: str, emb_dim: int, pretrained: bool = True):
        super().__init__()
        self.is_hf_siglip = "siglip" in model_name.lower() and "/" in model_name
        if self.is_hf_siglip:
            self.vision = AutoModel.from_pretrained(model_name).vision_model
            in_features = self.vision.config.hidden_size
        else:
            self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
            in_features = self.backbone.num_features
        self.neck = nn.Sequential(
            nn.Linear(in_features, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
            nn.PReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.vision(pixel_values=x).pooler_output if self.is_hf_siglip else self.backbone(x)
        return self.neck(feats)

    @torch.no_grad()
    def extract(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.forward(x), dim=1)


class TextBackboneNet(nn.Module):
    def __init__(self, model_name: str, emb_dim: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.neck = nn.Sequential(
            nn.Linear(self.encoder.config.hidden_size, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
            nn.PReLU(),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).expand(out.size()).float()
        return self.neck((out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9))

    @torch.no_grad()
    def extract(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.forward(input_ids, attention_mask), dim=1)


class ImgDS(Dataset):
    def __init__(self, paths, labels, tfm):
        self.paths, self.labels, self.tfm = paths, labels, tfm

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = self.tfm(Image.open(self.paths[i]).convert("RGB"))
        return x if self.labels is None else (x, int(self.labels[i]))


class TxtDS(Dataset):
    def __init__(self, titles, labels):
        self.titles, self.labels = titles, labels

    def __len__(self):
        return len(self.titles)

    def __getitem__(self, i):
        return self.titles[i] if self.labels is None else (self.titles[i], int(self.labels[i]))


def _auto_find(name: str, root: str = "/kaggle/input") -> str:
    p = Path(root)
    hits = sorted(p.rglob(name)) if p.exists() else []
    return str(hits[0]) if hits else ""


def _enrich_short_titles_with_ocr(df: pd.DataFrame, img_dir: str, max_words: int = 4) -> pd.DataFrame:
    """Optionally append EasyOCR text from packaging for short/noisy titles."""
    import easyocr

    reader = easyocr.Reader(["en", "vi"], gpu=torch.cuda.is_available())
    out = df.copy()
    titles = out["title"].tolist()
    enriched = 0
    for i, (t, fn) in enumerate(zip(titles, out["image"].tolist())):
        if len(t.split()) <= max_words:
            p = os.path.join(img_dir, fn)
            if os.path.exists(p):
                try:
                    ocr_txt = " ".join(reader.readtext(p, detail=0))
                    if ocr_txt.strip():
                        titles[i] = clean_text(f"{t} {ocr_txt}")
                        enriched += 1
                except Exception:
                    pass
    out["title"] = titles
    print(f"[OCR] Enriched {enriched}/{len(out)} short-title rows.")
    return out


def train_image_oof_and_gallery(df: pd.DataFrame, img_dir: str, args, out_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    oof = np.zeros((len(df), args.emb_dim), dtype=np.float32)
    paths = [os.path.join(img_dir, fn) for fn in df["image"].tolist()]
    mean, std = ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]) if "siglip" in args.img_model.lower() else ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    tr_tfm = transforms.Compose([transforms.RandomResizedCrop(args.img_size, scale=(0.8, 1.0)), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(mean, std)])
    va_tfm = transforms.Compose([transforms.Resize((args.img_size, args.img_size)), transforms.ToTensor(), transforms.Normalize(mean, std)])

    fold0_model = None
    for fold in sorted(df["fold"].unique()):
        tr_m = (df["fold"] != fold).to_numpy()
        va_m = (df["fold"] == fold).to_numpy()
        y_tr, _ = pd.factorize(df.loc[tr_m, "label_group"])
        model = ImageBackboneNet(args.img_model, args.emb_dim).to(device)
        head = SubCenterArcFace(args.emb_dim, int(y_tr.max() + 1)).to(device)
        opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=args.img_lr, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        tr_l = DataLoader(ImgDS([p for p, m in zip(paths, tr_m) if m], y_tr, tr_tfm), batch_size=args.img_batch, shuffle=True, num_workers=2, pin_memory=True)
        va_l = DataLoader(ImgDS([p for p, m in zip(paths, va_m) if m], None, va_tfm), batch_size=args.img_batch * 2, shuffle=False, num_workers=2, pin_memory=True)

        print(f"[Image Fold {fold}] backbone={args.img_model}, epochs={args.img_epochs}")
        for ep in range(args.img_epochs):
            model.train(); head.train()
            losses = []
            for x, y in tr_l:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    loss = head(model(x), y)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                losses.append(float(loss.item()))
            print(f"  ep {ep + 1}/{args.img_epochs} loss={np.mean(losses):.4f}")

        model.eval()
        vecs = []
        with torch.inference_mode():
            for x in va_l:
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    vecs.append(model.extract(x.to(device, non_blocking=True)).cpu().numpy())
        oof[va_m] = np.vstack(vecs).astype(np.float32)

        if fold == 0:
            torch.save({**model.state_dict(), "head.weight": head.weight.detach().cpu()}, out_dir / "img_model_fold0.pt")
            fold0_model = model
        else:
            del model, head

    # Build FULL 27,188-item gallery image embeddings synchronized in fold0 space
    print(f"[Gallery Image] Encoding all {len(paths)} items with fold0 model...")
    full_l = DataLoader(ImgDS(paths, None, va_tfm), batch_size=args.img_batch * 2, shuffle=False, num_workers=2, pin_memory=True)
    gal_vecs = []
    fold0_model.eval()
    with torch.inference_mode():
        for x in full_l:
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                gal_vecs.append(fold0_model.extract(x.to(device, non_blocking=True)).cpu().numpy())
    gallery_img = np.vstack(gal_vecs).astype(np.float32)
    np.save(out_dir / "oof_img_emb.npy", oof)
    np.save(out_dir / "gallery_img_emb.npy", gallery_img)
    idx_i = faiss.IndexFlatIP(args.emb_dim); idx_i.add(gallery_img)
    faiss.write_index(idx_i, str(out_dir / "gallery_img.faiss"))
    return oof, gallery_img


def train_text_oof_and_gallery(df: pd.DataFrame, extra_df: pd.DataFrame | None, args, out_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.txt_model)
    oof = np.zeros((len(df), args.emb_dim), dtype=np.float32)
    sh_titles = ["query: " + str(t) for t in df["title"].fillna("").tolist()]
    sh_grps = "sh_" + df["label_group"].astype(str)
    sh_folds = df["fold"].to_numpy()

    def _col(b):
        if isinstance(b[0], tuple):
            tx, ys = zip(*b)
            return tok(list(tx), truncation=True, max_length=64, padding=True, return_tensors="pt"), torch.tensor(ys, dtype=torch.long)
        return tok(list(b), truncation=True, max_length=64, padding=True, return_tensors="pt")

    fold0_model = None
    for fold in sorted(np.unique(sh_folds)):
        tr_t = [t for t, f in zip(sh_titles, sh_folds) if f != fold]
        tr_g = sh_grps[sh_folds != fold].tolist()
        if extra_df is not None:
            sub = extra_df[(extra_df["fold"] != fold) & (extra_df["group_size"] >= 2)]
            tr_t.extend("query: " + str(t) for t in sub["title"].fillna("").tolist())
            tr_g.extend(sub["label_group"].astype(str).tolist())
        y_tr, _ = pd.factorize(pd.Series(tr_g))
        va_t = [t for t, f in zip(sh_titles, sh_folds) if f == fold]

        model = TextBackboneNet(args.txt_model, args.emb_dim).to(device)
        head = SubCenterArcFace(args.emb_dim, int(y_tr.max() + 1)).to(device)
        opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=args.txt_lr, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        tr_l = DataLoader(TxtDS(tr_t, y_tr), batch_size=args.txt_batch, shuffle=True, collate_fn=_col)
        va_l = DataLoader(TxtDS(va_t, None), batch_size=args.txt_batch * 2, shuffle=False, collate_fn=_col)

        print(f"[Text Fold {fold}] rows={len(tr_t)}, epochs={args.txt_epochs}")
        for ep in range(args.txt_epochs):
            model.train(); head.train()
            losses = []
            for enc, y in tr_l:
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    loss = head(model(enc["input_ids"].to(device), enc["attention_mask"].to(device)), y.to(device))
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                losses.append(float(loss.item()))
            print(f"  ep {ep + 1}/{args.txt_epochs} loss={np.mean(losses):.4f}")

        model.eval()
        vecs = []
        with torch.inference_mode():
            for enc in va_l:
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    vecs.append(model.extract(enc["input_ids"].to(device), enc["attention_mask"].to(device)).cpu().numpy())
        oof[sh_folds == fold] = np.vstack(vecs).astype(np.float32)

        if fold == 0:
            torch.save({**model.state_dict(), "head.weight": head.weight.detach().cpu()}, out_dir / "txt_model_fold0.pt")
            fold0_model = model
        else:
            del model, head

    print(f"[Gallery Text] Encoding all {len(sh_titles)} items with fold0 model...")
    full_l = DataLoader(TxtDS(sh_titles, None), batch_size=args.txt_batch * 2, shuffle=False, collate_fn=_col)
    gal_vecs = []
    fold0_model.eval()
    with torch.inference_mode():
        for enc in full_l:
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                gal_vecs.append(fold0_model.extract(enc["input_ids"].to(device), enc["attention_mask"].to(device)).cpu().numpy())
    gallery_txt = np.vstack(gal_vecs).astype(np.float32)
    np.save(out_dir / "oof_txt_emb.npy", oof)
    np.save(out_dir / "gallery_txt_emb.npy", gallery_txt)
    idx_t = faiss.IndexFlatIP(args.emb_dim); idx_t.add(gallery_txt)
    faiss.write_index(idx_t, str(out_dir / "gallery_txt.faiss"))
    return oof, gallery_txt


def alpha_qe_per_fold(E: np.ndarray, folds: np.ndarray, k: int = 3, alpha: float = 3.0, tau_qe: float = 0.75) -> np.ndarray:
    out = np.zeros_like(E, dtype=np.float32)
    for f in np.unique(folds):
        m = folds == f
        Eb = np.ascontiguousarray(E[m], dtype=np.float32)
        idx = faiss.IndexFlatIP(Eb.shape[1]); idx.add(Eb)
        sims, idxs = idx.search(Eb, min(k + 1, len(Eb)))
        E_new = np.zeros_like(Eb)
        for i in range(len(Eb)):
            w = np.where(sims[i] > tau_qe, np.maximum(sims[i], 0.0) ** alpha, 0.0)
            w[0] = 1.0
            v = (w[:, None] * Eb[idxs[i]]).sum(axis=0)
            E_new[i] = v / (np.linalg.norm(v) + 1e-12)
        out[m] = E_new
    return out


def build_phash_lookup(phash_list: list[str], max_hamming: int = 4) -> list[set[int]]:
    n = len(phash_list)
    hashes = np.array([int(h, 16) if h else 0 for h in phash_list], dtype=np.uint64)
    valid = np.array([bool(h) for h in phash_list], dtype=bool)
    buckets = [set() for _ in range(n)]
    for start in range(0, n, 1024):
        end = min(start + 1024, n)
        dist = _BYTE_POPCOUNT[(hashes[start:end, None] ^ hashes[None, :]).view(np.uint8).reshape(end - start, n, 8)].sum(axis=2)
        rs, cs = np.where((dist <= max_hamming) & valid[start:end, None] & valid[None, :])
        for r, c in zip(rs.tolist(), cs.tolist()):
            if start + r != c:
                buckets[start + r].add(c)
    return buckets


def build_fold_features(df: pd.DataFrame, E_img: np.ndarray, E_txt: np.ndarray, E_tfidf: csr_matrix, fold: int, k_top: int = 50) -> pd.DataFrame:
    g_idx = np.where(df["fold"].to_numpy() == fold)[0]
    Ei, Et, Ef = E_img[g_idx], E_txt[g_idx], E_tfidf[g_idx]
    phashes = df["image_phash"].iloc[g_idx].fillna("").astype(str).tolist()
    labels_grp = df["label_group"].iloc[g_idx].tolist()
    attrs = [parse_attributes_v3(t) for t in df["title"].iloc[g_idx].fillna("").tolist()]
    n = len(g_idx); k_eff = min(k_top + 1, n)

    ii = faiss.IndexFlatIP(Ei.shape[1]); ii.add(Ei); sim_i, nbr_i = ii.search(Ei, k_eff)
    it = faiss.IndexFlatIP(Et.shape[1]); it.add(Et); sim_t, nbr_t = it.search(Et, k_eff)
    ph_b = build_phash_lookup(phashes, max_hamming=4)

    im, ime, ist = sim_i[:, 1:].max(axis=1), sim_i[:, 1:].mean(axis=1), sim_i[:, 1:].std(axis=1)
    tm, tme, tst = sim_t[:, 1:].max(axis=1), sim_t[:, 1:].mean(axis=1), sim_t[:, 1:].std(axis=1)

    rows = []
    for u in range(n):
        cands = (set(nbr_i[u].tolist()) | set(nbr_t[u].tolist()) | ph_b[u]) - {u, -1}
        au = attrs[u]
        for v in sorted(cands):
            av = attrs[v]
            si, st = float(np.dot(Ei[u], Ei[v])), float(np.dot(Et[u], Et[v]))
            sf = float(Ef[u].multiply(Ef[v]).sum())
            hd = (int(phashes[u], 16) ^ int(phashes[v], 16)).bit_count() if (phashes[u] and phashes[v]) else 64
            tri = [compare_num_sets(au[f"{k}_all"], av[f"{k}_all"]) for k in ("storage", "weight", "volume", "pack")]
            tc = int(bool(au["tiers"]) and bool(av["tiers"]) and au["tiers"] != av["tiers"])
            cu, cv = au["model_codes"], av["model_codes"]
            cj = len(cu & cv) / len(cu | cv) if (cu or cv) else 0.0
            cc = int(bool(cu) and bool(cv) and cj == 0.0)
            rows.append({
                "u": int(g_idx[u]), "v": int(g_idx[v]), "label": int(labels_grp[u] == labels_grp[v]),
                "s_img": si, "s_txt": st, "s_tfidf": sf, "phash_dist": hd, "s_prod": si * st, "s_diff": abs(si - st),
                "img_gap": float(im[u] - si), "img_z": float((si - ime[u]) / (ist[u] + 1e-6)),
                "txt_gap": float(tm[u] - st), "txt_z": float((st - tme[u]) / (tst[u] + 1e-6)),
                "phi_storage": tri[0], "phi_weight": tri[1], "phi_volume": tri[2], "phi_pack": tri[3],
                "code_jacc": cj, "tier_conflict": tc, "code_conflict": cc,
                "num_match": sum(x == 1 for x in tri) + int(cj > 0),
                "num_conflict": sum(x == -1 for x in tri) + tc + cc,
                "is_img_missing": 0, "is_txt_missing": 0,
            })
    return pd.DataFrame(rows)


def apply_dropout(df: pd.DataFrame, p_img: float = 0.15, p_txt: float = 0.15, seed: int = 42, mode: str | None = None) -> pd.DataFrame:
    out = df.copy()
    if mode == "no_img":
        out.loc[:, ["s_img", "phash_dist", "img_gap", "img_z", "s_prod", "s_diff"]] = np.nan
        out.loc[:, "is_img_missing"] = 1
        return out
    if mode == "no_txt":
        out.loc[:, ["s_txt", "s_tfidf", "txt_gap", "txt_z", "s_prod", "s_diff"]] = np.nan
        out.loc[:, "is_txt_missing"] = 1
        return out
    r = np.random.default_rng(seed).random(len(out))
    mi, mt = r < p_img, (r >= p_img) & (r < p_img + p_txt)
    out.loc[mi, ["s_img", "phash_dist", "img_gap", "img_z", "s_prod", "s_diff"]] = np.nan; out.loc[mi, "is_img_missing"] = 1
    out.loc[mt, ["s_txt", "s_tfidf", "txt_gap", "txt_z", "s_prod", "s_diff"]] = np.nan; out.loc[mt, "is_txt_missing"] = 1
    return out


def sample_aa_hnm(df: pd.DataFrame, lam: float = 0.5, neg_pos_ratio: int = 5, beta: float = 1.5, seed: int = 42) -> pd.DataFrame:
    pos, neg = df[df["label"] == 1].copy(), df[df["label"] == 0].copy()
    neg["hardness"] = 0.5 * (neg["s_img"] + neg["s_txt"]) + lam * (neg["num_conflict"] >= 1).astype(float)
    target = min(len(neg), len(pos) * neg_pos_ratio)
    n_c = min(int(0.4 * target), int((neg["num_conflict"] >= 1).sum()))
    neg_c = neg[neg["num_conflict"] >= 1].nlargest(n_c, "hardness")
    rem = neg.drop(neg_c.index)
    n_s = min(int(0.4 * target), len(rem))
    neg_s = rem.nlargest(n_s, "hardness")
    rem = rem.drop(neg_s.index)
    n_e = min(target - len(neg_c) - len(neg_s), len(rem))
    neg_e = rem.sample(n=n_e, random_state=seed) if n_e > 0 else rem.iloc[0:0]
    out = pd.concat([pos, neg_c, neg_s, neg_e], ignore_index=True).drop(columns=["hardness"])
    out["sample_weight"] = 1.0 + beta * ((out["label"] == 0) & (out["num_conflict"] >= 1)).astype(float)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def rowwise_f1_graph(df_pairs: pd.DataFrame, probs: np.ndarray, sub_df: pd.DataFrame, tau: float, tau_soft: float | None = 0.35) -> dict:
    pids = sub_df["posting_id"].tolist()
    grp_map = sub_df.groupby("label_group")["posting_id"].apply(set).to_dict()
    true_groups = {r.posting_id: grp_map[r.label_group] for r in sub_df.itertuples()}
    idx_to_pid = {i: p for i, p in zip(sub_df.index.tolist(), pids)}

    G = nx.Graph(); G.add_nodes_from(pids)
    sym, conflicts, adj = {}, set(), {p: [] for p in pids}
    for u, v, sc, nc in zip(df_pairs["u"].to_numpy(), df_pairs["v"].to_numpy(), probs, df_pairs["num_conflict"].to_numpy()):
        pu, pv = idx_to_pid.get(int(u)), idx_to_pid.get(int(v))
        if not pu or not pv or pu == pv:
            continue
        pair = (pu, pv) if pu < pv else (pv, pu)
        sym.setdefault(pair, []).append(float(sc))
        if nc >= 1:
            conflicts.add(pair)

    for (pu, pv), vals in sym.items():
        ps = float(np.mean(vals))
        adj[pu].append((pv, ps)); adj[pv].append((pu, ps))
        if ps >= tau:
            G.add_edge(pu, pv, weight=ps)

    for comp in list(nx.connected_components(G)):
        if len(comp) < 2:
            continue
        nodes = sorted(comp)
        subG = G.subgraph(nodes).copy()
        for a, b in [(nodes[i], nodes[j]) for i in range(len(nodes)) for j in range(i + 1, len(nodes)) if (nodes[i], nodes[j]) in conflicts]:
            while nx.has_path(subG, a, b):
                path = nx.shortest_path(subG, a, b)
                weak = min(((path[i], path[i + 1]) for i in range(len(path) - 1)), key=lambda e: subG[e[0]][e[1]]["weight"])
                subG.remove_edge(*weak)
                if G.has_edge(*weak):
                    G.remove_edge(*weak)

    if tau_soft is not None:
        for pid in [p for p in pids if G.degree(p) == 0]:
            for nbr, ps in sorted(adj[pid], key=lambda x: x[1], reverse=True):
                if ps < tau_soft:
                    break
                comp = nx.node_connected_component(G, nbr)
                if not any(((pid, x) if pid < x else (x, pid)) in conflicts for x in comp):
                    G.add_edge(pid, nbr, weight=ps)
                    break

    pred_groups = {p: c for c in nx.connected_components(G) for p in c}
    f1s, tp, fp, fn = [], 0, 0, 0
    for pid, t_set in true_groups.items():
        p_set = pred_groups.get(pid, {pid}) | {pid}
        f1s.append((2.0 * len(t_set & p_set)) / (len(t_set) + len(p_set)))
        for o in p_set:
            if o > pid:
                tp += int(o in t_set); fp += int(o not in t_set)
        for o in t_set:
            if o > pid and o not in p_set:
                fn += 1
    return {"rowwise_f1": round(float(np.mean(f1s)), 4), "precision": round(tp / max(tp + fp, 1), 4), "recall": round(tp / max(tp + fn, 1), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shopee-csv", default="")
    ap.add_argument("--img-dir", default="")
    ap.add_argument("--pricerunner-parquet", default="")
    ap.add_argument("--out-dir", default="/kaggle/working/productmatch_deploy_v3")
    ap.add_argument("--img-model", default="google/siglip2-base-patch16-224")
    ap.add_argument("--txt-model", default="intfloat/multilingual-e5-base")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--emb-dim", type=int, default=512)
    ap.add_argument("--k-top", type=int, default=50)
    ap.add_argument("--img-epochs", type=int, default=6)
    ap.add_argument("--txt-epochs", type=int, default=5)
    ap.add_argument("--img-batch", type=int, default=32)
    ap.add_argument("--txt-batch", type=int, default=64)
    ap.add_argument("--img-lr", type=float, default=5e-5)
    ap.add_argument("--txt-lr", type=float, default=5e-5)
    ap.add_argument("--use-ocr", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not args.shopee_csv:
        args.shopee_csv = _auto_find("train.csv")
    if not args.img_dir:
        args.img_dir = str(Path(args.shopee_csv).parent / "train_images")
    if not args.pricerunner_parquet:
        args.pricerunner_parquet = _auto_find("pricerunner_folds.parquet")

    seed_everything(args.seed)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.shopee_csv)
    df["title"] = df["title"].map(clean_text)
    if args.use_ocr:
        df = _enrich_short_titles_with_ocr(df, args.img_dir)
    df = make_folds(df, n_splits=5, seed=args.seed)
    parsed = [parse_attributes_v3(t) for t in df["title"]]
    for k in ("storage", "weight", "volume", "pack"):
        df[k] = [p[k] for p in parsed]
    df["tiers"] = ["|".join(sorted(p["tiers"])) for p in parsed]
    df["model_codes"] = ["|".join(sorted(p["model_codes"])) for p in parsed]
    df.to_parquet(out_dir / "train_folds.parquet", index=False)
    df.to_parquet(out_dir / "gallery.parquet", index=False)  # Full 27,188-item gallery!

    extra_df = pd.read_parquet(args.pricerunner_parquet) if args.pricerunner_parquet and os.path.exists(args.pricerunner_parquet) else None

    oof_img, _ = train_image_oof_and_gallery(df, args.img_dir, args, out_dir)
    oof_txt, _ = train_text_oof_and_gallery(df, extra_df, args, out_dir)

    w_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=25000, sublinear_tf=True)
    c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=25000, sublinear_tf=True)
    corpus = df["title"].tolist() + (extra_df["title"].tolist() if extra_df is not None else [])
    w_vec.fit(corpus); c_vec.fit(corpus)
    joblib.dump({"word": w_vec, "char": c_vec}, out_dir / "tfidf_vectorizers.joblib")
    E_tfidf = hstack([w_vec.transform(df["title"]), c_vec.transform(df["title"])]).tocsr()
    save_npz(out_dir / "gallery_tfidf.npz", E_tfidf)

    folds = df["fold"].to_numpy()
    E_img_qe = alpha_qe_per_fold(oof_img, folds)
    E_txt_qe = alpha_qe_per_fold(oof_txt, folds)

    tr_all = pd.concat([build_fold_features(df, E_img_qe, E_txt_qe, E_tfidf, f, k_top=args.k_top) for f in (0, 1, 2)], ignore_index=True)
    va_df = build_fold_features(df, E_img_qe, E_txt_qe, E_tfidf, 3, k_top=args.k_top)
    te_df = build_fold_features(df, E_img_qe, E_txt_qe, E_tfidf, 4, k_top=args.k_top)

    tr_s = apply_dropout(sample_aa_hnm(tr_all, seed=args.seed), 0.15, 0.15, seed=args.seed)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=args.seed)
    oof_p = np.zeros(len(tr_s), dtype=np.float32)
    for ti, vi in skf.split(tr_s, tr_s["label"]):
        m = lgb.LGBMClassifier(n_estimators=800, learning_rate=0.05, num_leaves=63, random_state=args.seed, verbose=-1)
        m.fit(tr_s.iloc[ti][FEATURE_COLS], tr_s.iloc[ti]["label"], sample_weight=tr_s.iloc[ti]["sample_weight"])
        oof_p[vi] = m.predict_proba(tr_s.iloc[vi][FEATURE_COLS])[:, 1]
    tr_s.loc[(tr_s["label"] == 0) & (oof_p > 0.5), "sample_weight"] *= 2.0

    lgb_m = lgb.LGBMClassifier(n_estimators=1200, learning_rate=0.03, num_leaves=63, random_state=args.seed, verbose=-1)
    lgb_m.fit(tr_s[FEATURE_COLS], tr_s["label"], sample_weight=tr_s["sample_weight"], eval_set=[(va_df[FEATURE_COLS], va_df["label"])], callbacks=[lgb.early_stopping(50, verbose=False)])
    lgb_m.booster_.save_model(str(out_dir / "lgb_reranker_best.txt"))

    use_cb = False
    cb_m = None
    try:
        from catboost import CatBoostClassifier

        cb_m = CatBoostClassifier(iterations=1200, learning_rate=0.05, depth=6, random_seed=args.seed, verbose=False)
        cb_m.fit(tr_s[FEATURE_COLS], tr_s["label"], sample_weight=tr_s["sample_weight"], eval_set=(va_df[FEATURE_COLS], va_df["label"]), early_stopping_rounds=50, verbose=False)
        cb_m.save_model(str(out_dir / "cb_reranker_best.cbm"))
        use_cb = True
    except ImportError:
        pass

    def _ens_pred(frame: pd.DataFrame) -> np.ndarray:
        pl = lgb_m.predict_proba(frame[FEATURE_COLS])[:, 1]
        if use_cb and cb_m is not None:
            return 0.6 * pl + 0.4 * cb_m.predict_proba(frame[FEATURE_COLS])[:, 1]
        return pl

    va_probs = _ens_pred(va_df)
    va_sub = df[df["fold"] == 3]
    best_tau, best_val_f1, best_soft = 0.55, -1.0, 0.35
    for tau in np.linspace(0.30, 0.80, 26):
        m = rowwise_f1_graph(va_df, va_probs, va_sub, float(tau), tau_soft=best_soft)
        if m["rowwise_f1"] > best_val_f1:
            best_val_f1, best_tau = m["rowwise_f1"], float(tau)

    te_sub = df[df["fold"] == 4]
    metrics = {"val_f1_clean": best_val_f1, "best_tau": round(best_tau, 3), "tau_soft": best_soft, "ensemble_cb": use_cb, "test_fold4": {}}
    for mode in ("clean", "no_img", "no_txt"):
        te_m = apply_dropout(te_df, mode=None if mode == "clean" else mode)
        metrics["test_fold4"][mode] = rowwise_f1_graph(te_m, _ens_pred(te_m), te_sub, best_tau, tau_soft=best_soft)

    sys_cfg = {
        "img_model_name": args.img_model, "txt_model_name": args.txt_model,
        "img_size": args.img_size, "emb_dim": args.emb_dim, "k_top": args.k_top,
        "feature_cols": FEATURE_COLS, "best_tau": round(best_tau, 3),
        "tau_soft": best_soft, "val_f1_clean": best_val_f1,
        "ensemble_catboost": use_cb, "used_ocr": args.use_ocr,
        "gallery_full": True, "gallery_size": int(len(df)),
    }
    (out_dir / "system_config.json").write_text(json.dumps(sys_cfg, indent=2), encoding="utf-8")
    (out_dir / "kaggle_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    md = [
        "# ProductMatch v3 — Full Gallery + Ensemble + Set-Attr Report",
        f"- **Image Backbone:** `{args.img_model}` (`img_size={args.img_size}`)",
        f"- **Text Backbone:** `{args.txt_model}` | **OCR:** `{args.use_ocr}` | **K_top:** `{args.k_top}`",
        f"- **Ensemble CatBoost:** `{use_cb}` | **Full Gallery Size:** `{len(df):,}`",
        f"- **Best tau (Fold 3):** `{best_tau:.3f}` (`tau_soft={best_soft}`) | **Val F1:** `{best_val_f1:.4f}`",
        "", "| Chế độ (Fold 4) | Row-wise F1 | Precision | Recall |", "|---|---:|---:|---:|",
    ]
    for mode, m in metrics["test_fold4"].items():
        md.append(f"| `{mode}` | {m['rowwise_f1']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} |")
    (out_dir / "kaggle_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    zip_path = out_dir.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
        for p in out_dir.iterdir():
            zf.write(p, arcname=p.name)
    print(f"Packaged {zip_path}")


if __name__ == "__main__":
    main()
