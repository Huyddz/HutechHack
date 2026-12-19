"""Self-contained Kaggle GPU training & full benchmark report script for ProductMatch.

Trains:
  1. Image Encoder (ConvNeXt-small + Sub-center ArcFace, AMP fp16)
  2. Text Encoder (multilingual-e5-base + Sub-center ArcFace on Shopee + PriceRunner)
  3. Word + Char-wb TF-IDF vectorizers
  4. LightGBM Reranker (21 features, AA-HNM, Modality Dropout, 2-round Iterative Hard Mining)
  5. Stage 4 Graph Post-Processing (Reciprocal Filter + Conflict-Aware Edge Pruning)

Exports:
  - /kaggle/working/productmatch_deploy_v2/ (weights, config, OOF embeddings, reports)
  - /kaggle/working/productmatch_deploy_v2.zip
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
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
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


def parse_attributes_dict(title: str) -> dict:
    if not title or not str(title).strip():
        return {"storage": None, "weight": None, "volume": None, "pack": None, "tiers": set(), "model_codes": set()}
    clean = re.sub(
        r"(\d+(?:\.\d+)?)(gb|tb|mb|kg|gr|gram|g|ml|l|pcs|pc|pack|isi|box|cm|mm)\b",
        lambda m: m.group(0) if m.group(0) in ("4g", "5g") else f"{m.group(1)} {m.group(2)}",
        strip_accents(str(title)).lower(),
    )
    res = {"storage": None, "weight": None, "volume": None, "pack": None}
    for k, umap in UNIT_MAP.items():
        m = re.findall(rf"(\d+(?:\.\d+)?)\s*({'|'.join(umap.keys())})\b", clean)
        if m:
            res[k] = round(float(m[0][0]) * umap[m[0][1]], 3)
    tokens = re.findall(r"[a-z0-9\-]+", clean)
    res["tiers"] = {t for t in tokens if t in TIERS}
    res["model_codes"] = {
        t.replace("-", "")
        for t in tokens
        if any(c.isalpha() for c in t) and any(c.isdigit() for c in t)
        and len(t) >= 3 and not any(t.endswith(u) for u in UNIT_TOKENS)
    }
    return res


def compare_num(a, b, tol: float = 0.02) -> int:
    if a is None or b is None or pd.isna(a) or pd.isna(b):
        return 0
    return 1 if abs(float(a) - float(b)) / max(float(a), float(b), 1e-9) <= tol else -1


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


# ---------------- Models ----------------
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
        logits = (one_hot * phi + (1.0 - one_hot) * cosine) * self.s
        return F.cross_entropy(logits, labels)


class ShopeeImageNet(nn.Module):
    def __init__(self, model_name: str, emb_dim: int, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self.neck = nn.Sequential(
            nn.Linear(self.backbone.num_features, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
            nn.PReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.neck(self.backbone(x))

    @torch.no_grad()
    def extract(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.forward(x), dim=1)


class ShopeeTextNet(nn.Module):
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
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return self.neck(pooled)

    @torch.no_grad()
    def extract(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.forward(input_ids, attention_mask), dim=1)


class ImgDataset(Dataset):
    def __init__(self, paths, labels, tfm):
        self.paths, self.labels, self.tfm = paths, labels, tfm

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        x = self.tfm(img)
        return x if self.labels is None else (x, int(self.labels[i]))


class TxtDataset(Dataset):
    def __init__(self, titles, labels):
        self.titles, self.labels = titles, labels

    def __len__(self):
        return len(self.titles)

    def __getitem__(self, i):
        return self.titles[i] if self.labels is None else (self.titles[i], int(self.labels[i]))


def train_image_oof(df: pd.DataFrame, img_dir: str, args, out_dir: Path) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    oof = np.zeros((len(df), args.emb_dim), dtype=np.float32)
    paths = [os.path.join(img_dir, fn) for fn in df["image"].tolist()]

    tr_tfm = transforms.Compose([
        transforms.RandomResizedCrop(args.img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    va_tfm = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    for fold in sorted(df["fold"].unique()):
        tr_mask = (df["fold"] != fold).to_numpy()
        va_mask = (df["fold"] == fold).to_numpy()
        y_tr, _ = pd.factorize(df.loc[tr_mask, "label_group"])
        n_cls = int(y_tr.max() + 1)

        model = ShopeeImageNet(args.img_model, args.emb_dim, pretrained=True).to(device)
        head = SubCenterArcFace(args.emb_dim, n_cls, k_sub=3, s=30.0, m=0.4).to(device)
        opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=args.img_lr, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

        tr_loader = DataLoader(
            ImgDataset([p for p, m in zip(paths, tr_mask) if m], y_tr, tr_tfm),
            batch_size=args.img_batch, shuffle=True, num_workers=2, pin_memory=True,
        )
        va_loader = DataLoader(
            ImgDataset([p for p, m in zip(paths, va_mask) if m], None, va_tfm),
            batch_size=args.img_batch * 2, shuffle=False, num_workers=2, pin_memory=True,
        )

        print(f"[Image Fold {fold}] classes={n_cls}, epochs={args.img_epochs}")
        for ep in range(args.img_epochs):
            model.train(); head.train()
            losses = []
            for x, y in tr_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    loss = head(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                losses.append(float(loss.item()))
            print(f"  ep {ep + 1}/{args.img_epochs} loss={np.mean(losses):.4f}")

        model.eval()
        vecs = []
        with torch.inference_mode():
            for x in va_loader:
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    vecs.append(model.extract(x.to(device, non_blocking=True)).cpu().numpy())
        oof[va_mask] = np.vstack(vecs).astype(np.float32)

        if fold == 0:
            state = {**model.state_dict(), "head.weight": head.weight.detach().cpu()}
            torch.save(state, out_dir / "img_model_fold0.pt")

    np.save(out_dir / "oof_img_emb.npy", oof)
    return oof


def train_text_oof(shopee_df: pd.DataFrame, extra_text_df: pd.DataFrame | None, args, out_dir: Path) -> np.ndarray:
    """Train 5-fold text encoder on Shopee + optional PriceRunner (groups>=2); export Shopee OOF."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.txt_model)
    oof_shopee = np.zeros((len(shopee_df), args.emb_dim), dtype=np.float32)

    sh_titles = ["query: " + str(t) for t in shopee_df["title"].fillna("").tolist()]
    sh_groups = "sh_" + shopee_df["label_group"].astype(str)
    sh_folds = shopee_df["fold"].to_numpy()

    def _collate(batch):
        if isinstance(batch[0], tuple):
            txts, ys = zip(*batch)
            enc = tokenizer(list(txts), truncation=True, max_length=64, padding=True, return_tensors="pt")
            return enc, torch.tensor(ys, dtype=torch.long)
        return tokenizer(list(batch), truncation=True, max_length=64, padding=True, return_tensors="pt")

    for fold in sorted(np.unique(sh_folds)):
        tr_titles = [t for t, f in zip(sh_titles, sh_folds) if f != fold]
        tr_grps = sh_groups[sh_folds != fold].tolist()

        if extra_text_df is not None and len(extra_text_df) > 0:
            sub = extra_text_df[(extra_text_df["fold"] != fold) & (extra_text_df["group_size"] >= 2)]
            tr_titles.extend("query: " + str(t) for t in sub["title"].fillna("").tolist())
            tr_grps.extend(sub["label_group"].astype(str).tolist())

        y_tr, _ = pd.factorize(pd.Series(tr_grps))
        n_cls = int(y_tr.max() + 1)

        va_titles = [t for t, f in zip(sh_titles, sh_folds) if f == fold]
        va_mask = sh_folds == fold

        model = ShopeeTextNet(args.txt_model, args.emb_dim).to(device)
        head = SubCenterArcFace(args.emb_dim, n_cls, k_sub=3, s=30.0, m=0.4).to(device)
        opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=args.txt_lr, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

        tr_loader = DataLoader(TxtDataset(tr_titles, y_tr), batch_size=args.txt_batch, shuffle=True, collate_fn=_collate)
        va_loader = DataLoader(TxtDataset(va_titles, None), batch_size=args.txt_batch * 2, shuffle=False, collate_fn=_collate)

        print(f"[Text Fold {fold}] train_rows={len(tr_titles)}, classes={n_cls}, epochs={args.txt_epochs}")
        for ep in range(args.txt_epochs):
            model.train(); head.train()
            losses = []
            for enc, y in tr_loader:
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    emb = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
                    loss = head(emb, y.to(device))
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                losses.append(float(loss.item()))
            print(f"  ep {ep + 1}/{args.txt_epochs} loss={np.mean(losses):.4f}")

        model.eval()
        vecs = []
        with torch.inference_mode():
            for enc in va_loader:
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    vecs.append(model.extract(enc["input_ids"].to(device), enc["attention_mask"].to(device)).cpu().numpy())
        oof_shopee[va_mask] = np.vstack(vecs).astype(np.float32)

        if fold == 0:
            state = {**model.state_dict(), "head.weight": head.weight.detach().cpu()}
            torch.save(state, out_dir / "txt_model_fold0.pt")

    np.save(out_dir / "oof_txt_emb.npy", oof_shopee)
    return oof_shopee


# ---------------- Retrieval & Rerank ----------------
def alpha_qe_per_fold(E: np.ndarray, folds: np.ndarray, k: int = 3, alpha: float = 3.0, tau_qe: float = 0.75) -> np.ndarray:
    out = np.zeros_like(E, dtype=np.float32)
    for f in np.unique(folds):
        mask = folds == f
        Eb = np.ascontiguousarray(E[mask], dtype=np.float32)
        idx = faiss.IndexFlatIP(Eb.shape[1])
        idx.add(Eb)
        sims, idxs = idx.search(Eb, min(k + 1, len(Eb)))
        E_new = np.zeros_like(Eb)
        for i in range(len(Eb)):
            w = np.where(sims[i] > tau_qe, np.maximum(sims[i], 0.0) ** alpha, 0.0)
            w[0] = 1.0
            v = (w[:, None] * Eb[idxs[i]]).sum(axis=0)
            E_new[i] = v / (np.linalg.norm(v) + 1e-12)
        out[mask] = E_new
    return out


def build_phash_lookup(phash_list: list[str], max_hamming: int = 4) -> list[set[int]]:
    n = len(phash_list)
    hashes = np.array([int(h, 16) if h else 0 for h in phash_list], dtype=np.uint64)
    valid = np.array([bool(h) for h in phash_list], dtype=bool)
    buckets = [set() for _ in range(n)]
    for start in range(0, n, 1024):
        end = min(start + 1024, n)
        xor_m = hashes[start:end, None] ^ hashes[None, :]
        dist = _BYTE_POPCOUNT[xor_m.view(np.uint8).reshape(end - start, n, 8)].sum(axis=2)
        rows, cols = np.where((dist <= max_hamming) & valid[start:end, None] & valid[None, :])
        for r, c in zip(rows.tolist(), cols.tolist()):
            u = start + r
            if u != c:
                buckets[u].add(c)
    return buckets


def build_fold_features(df: pd.DataFrame, E_img: np.ndarray, E_txt: np.ndarray, E_tfidf: csr_matrix, fold: int, k_top: int = 30) -> pd.DataFrame:
    g_idx = np.where(df["fold"].to_numpy() == fold)[0]
    Ei, Et, Ef = E_img[g_idx], E_txt[g_idx], E_tfidf[g_idx]
    phashes = df["image_phash"].iloc[g_idx].fillna("").astype(str).tolist()
    labels_grp = df["label_group"].iloc[g_idx].tolist()
    attrs = [parse_attributes_dict(t) for t in df["title"].iloc[g_idx].fillna("").tolist()]
    n = len(g_idx)
    k_eff = min(k_top + 1, n)

    idx_i = faiss.IndexFlatIP(Ei.shape[1]); idx_i.add(Ei); sim_i, nbr_i = idx_i.search(Ei, k_eff)
    idx_t = faiss.IndexFlatIP(Et.shape[1]); idx_t.add(Et); sim_t, nbr_t = idx_t.search(Et, k_eff)
    ph_buckets = build_phash_lookup(phashes, max_hamming=4)

    img_max, img_mean, img_std = sim_i[:, 1:].max(axis=1), sim_i[:, 1:].mean(axis=1), sim_i[:, 1:].std(axis=1)
    txt_max, txt_mean, txt_std = sim_t[:, 1:].max(axis=1), sim_t[:, 1:].mean(axis=1), sim_t[:, 1:].std(axis=1)

    rows = []
    for u in range(n):
        cands = (set(nbr_i[u].tolist()) | set(nbr_t[u].tolist()) | ph_buckets[u]) - {u, -1}
        au = attrs[u]
        for v in sorted(cands):
            av = attrs[v]
            si = float(np.dot(Ei[u], Ei[v]))
            st = float(np.dot(Et[u], Et[v]))
            sf = float(Ef[u].multiply(Ef[v]).sum())
            hd = (int(phashes[u], 16) ^ int(phashes[v], 16)).bit_count() if (phashes[u] and phashes[v]) else 64
            tri = [compare_num(au[k], av[k]) for k in ("storage", "weight", "volume", "pack")]
            tc = int(bool(au["tiers"]) and bool(av["tiers"]) and au["tiers"] != av["tiers"])
            cu, cv = au["model_codes"], av["model_codes"]
            cj = len(cu & cv) / len(cu | cv) if (cu or cv) else 0.0
            cc = int(bool(cu) and bool(cv) and cj == 0.0)
            rows.append({
                "u": int(g_idx[u]), "v": int(g_idx[v]),
                "label": int(labels_grp[u] == labels_grp[v]),
                "s_img": si, "s_txt": st, "s_tfidf": sf, "phash_dist": hd,
                "s_prod": si * st, "s_diff": abs(si - st),
                "img_gap": float(img_max[u] - si), "img_z": float((si - img_mean[u]) / (img_std[u] + 1e-6)),
                "txt_gap": float(txt_max[u] - st), "txt_z": float((st - txt_mean[u]) / (txt_std[u] + 1e-6)),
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
    rng = np.random.default_rng(seed)
    r = rng.random(len(out))
    mi = r < p_img
    mt = (r >= p_img) & (r < p_img + p_txt)
    out.loc[mi, ["s_img", "phash_dist", "img_gap", "img_z", "s_prod", "s_diff"]] = np.nan
    out.loc[mi, "is_img_missing"] = 1
    out.loc[mt, ["s_txt", "s_tfidf", "txt_gap", "txt_z", "s_prod", "s_diff"]] = np.nan
    out.loc[mt, "is_txt_missing"] = 1
    return out


def sample_aa_hnm(df: pd.DataFrame, lam: float = 0.5, neg_pos_ratio: int = 5, beta: float = 1.5, seed: int = 42) -> pd.DataFrame:
    pos = df[df["label"] == 1].copy()
    neg = df[df["label"] == 0].copy()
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


def rowwise_f1_from_graph(df_pairs: pd.DataFrame, probs: np.ndarray, sub_df: pd.DataFrame, tau: float, prune_conflicts: bool = True) -> dict:
    pids = sub_df["posting_id"].tolist()
    grp_map = sub_df.groupby("label_group")["posting_id"].apply(set).to_dict()
    true_groups = {r.posting_id: grp_map[r.label_group] for r in sub_df.itertuples()}
    all_pids_set = set(pids)

    G = nx.Graph(); G.add_nodes_from(pids)
    idx_to_pid = {i: p for i, p in zip(sub_df.index.tolist(), pids)}
    sym = {}
    conflicts = set()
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
        if ps >= tau:
            G.add_edge(pu, pv, weight=ps)

    if prune_conflicts and conflicts:
        for comp in list(nx.connected_components(G)):
            if len(comp) < 2:
                continue
            nodes = sorted(comp)
            subG = G.subgraph(nodes).copy()
            cc = [(nodes[i], nodes[j]) for i in range(len(nodes)) for j in range(i + 1, len(nodes)) if (nodes[i], nodes[j]) in conflicts]
            for a, b in cc:
                while nx.has_path(subG, a, b):
                    path = nx.shortest_path(subG, a, b)
                    weak = min(((path[i], path[i + 1]) for i in range(len(path) - 1)), key=lambda e: subG[e[0]][e[1]]["weight"])
                    subG.remove_edge(*weak)
                    if G.has_edge(*weak):
                        G.remove_edge(*weak)

    pred_groups = {pid: comp for comp in nx.connected_components(G) for pid in comp}
    f1s = []
    tp = fp = fn = 0
    for pid, t_set in true_groups.items():
        p_set = pred_groups.get(pid, {pid}) | {pid}
        inter = len(t_set & p_set)
        f1s.append((2.0 * inter) / (len(t_set) + len(p_set)))
        for o in p_set:
            if o > pid:
                if o in t_set:
                    tp += 1
                else:
                    fp += 1
        for o in t_set:
            if o > pid and o not in p_set:
                fn += 1
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {"rowwise_f1": round(float(np.mean(f1s)), 4), "precision": round(prec, 4), "recall": round(rec, 4)}


def _auto_find(name: str, root: str = "/kaggle/input") -> str:
    root_p = Path(root)
    if not root_p.exists():
        return ""
    matches = sorted(root_p.rglob(name))
    return str(matches[0]) if matches else ""


def _best_tau_bin(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, dict]:
    best_tau, best_f1 = 0.5, -1.0
    for tau in np.linspace(0.20, 0.90, 71):
        pred = (scores >= tau).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_tau = float(f1), float(tau)
    pred_b = (scores >= best_tau).astype(int)
    return float(best_tau), {
        "precision": round(float(precision_score(y_true, pred_b, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred_b, zero_division=0)), 4),
        "f1": round(float(best_f1), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "best_tau": round(best_tau, 3),
    }


def evaluate_abo_benchmark(abo_tr_path: str, abo_te_path: str, seed: int = 42) -> dict:
    abo_feats = [
        "s_img", "s_txt", "s_prod", "s_diff",
        "phi_storage", "phi_weight", "phi_volume", "phi_pack",
        "code_jacc", "tier_conflict", "code_conflict",
        "num_match", "num_conflict", "is_img_missing", "is_txt_missing",
    ]
    abo_tr = pd.read_parquet(abo_tr_path)
    abo_te = pd.read_parquet(abo_te_path)
    y_te = abo_te["label"].to_numpy()
    rng = np.random.default_rng(seed)
    is_val = rng.random(len(abo_tr)) < 0.2
    tr_sub, va_sub = abo_tr[~is_val].reset_index(drop=True), abo_tr[is_val].reset_index(drop=True)
    y_va = va_sub["label"].to_numpy()

    def _drop(df_in: pd.DataFrame, mode: str) -> pd.DataFrame:
        o = df_in.copy()
        if mode == "no_img":
            o.loc[:, ["s_img", "s_prod", "s_diff"]] = np.nan
            o.loc[:, "is_img_missing"] = 1
        elif mode == "no_txt":
            o.loc[:, ["s_txt", "s_prod", "s_diff"]] = np.nan
            o.loc[:, "is_txt_missing"] = 1
        return o

    # C0: avg cosine
    t0, _ = _best_tau_bin(y_va, (0.5 * (va_sub["s_img"] + va_sub["s_txt"])).to_numpy())
    sc0 = (0.5 * (abo_te["s_img"] + abo_te["s_txt"])).to_numpy()
    p0 = (sc0 >= t0).astype(int)
    res = {
        "C0_siglip2_avg_cosine": {
            "precision": round(float(precision_score(y_te, p0, zero_division=0)), 4),
            "recall": round(float(recall_score(y_te, p0, zero_division=0)), 4),
            "f1": round(float(f1_score(y_te, p0, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_te, sc0)), 4),
            "pr_auc": round(float(average_precision_score(y_te, sc0)), 4),
            "best_tau": round(t0, 3),
        }
    }

    # C1: LightGBM standard
    m1 = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=seed, verbose=-1)
    m1.fit(tr_sub[abo_feats], tr_sub["label"], eval_set=[(va_sub[abo_feats], y_va)], callbacks=[lgb.early_stopping(50, verbose=False)])
    t1, _ = _best_tau_bin(y_va, m1.predict_proba(va_sub[abo_feats])[:, 1])
    sc1 = m1.predict_proba(abo_te[abo_feats])[:, 1]
    p1 = (sc1 >= t1).astype(int)
    res["C1_lgbm_attrs_standard"] = {
        "precision": round(float(precision_score(y_te, p1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_te, p1, zero_division=0)), 4),
        "f1": round(float(f1_score(y_te, p1, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_te, sc1)), 4),
        "pr_auc": round(float(average_precision_score(y_te, sc1)), 4),
        "best_tau": round(t1, 3),
    }

    # C2: AA-HNM + Modality Dropout + 2-round IHM
    tr_adv = sample_aa_hnm(tr_sub, seed=seed)
    rng2 = np.random.default_rng(seed)
    r = rng2.random(len(tr_adv))
    mi, mt = r < 0.15, (r >= 0.15) & (r < 0.30)
    tr_adv.loc[mi, ["s_img", "s_prod", "s_diff"]] = np.nan; tr_adv.loc[mi, "is_img_missing"] = 1
    tr_adv.loc[mt, ["s_txt", "s_prod", "s_diff"]] = np.nan; tr_adv.loc[mt, "is_txt_missing"] = 1
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof_p = np.zeros(len(tr_adv), dtype=np.float32)
    for ti, vi in skf.split(tr_adv, tr_adv["label"]):
        mtmp = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=seed, verbose=-1)
        mtmp.fit(tr_adv.iloc[ti][abo_feats], tr_adv.iloc[ti]["label"], sample_weight=tr_adv.iloc[ti]["sample_weight"])
        oof_p[vi] = mtmp.predict_proba(tr_adv.iloc[vi][abo_feats])[:, 1]
    tr_adv.loc[(tr_adv["label"] == 0) & (oof_p > 0.5), "sample_weight"] *= 2.0
    m2 = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=31, random_state=seed, verbose=-1)
    m2.fit(tr_adv[abo_feats], tr_adv["label"], sample_weight=tr_adv["sample_weight"], eval_set=[(va_sub[abo_feats], y_va)], callbacks=[lgb.early_stopping(50, verbose=False)])
    t2, _ = _best_tau_bin(y_va, m2.predict_proba(va_sub[abo_feats])[:, 1])
    sc2 = m2.predict_proba(abo_te[abo_feats])[:, 1]
    p2 = (sc2 >= t2).astype(int)
    res["C2_lgbm_aahnm_dropout_ihm"] = {
        "precision": round(float(precision_score(y_te, p2, zero_division=0)), 4),
        "recall": round(float(recall_score(y_te, p2, zero_division=0)), 4),
        "f1": round(float(f1_score(y_te, p2, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_te, sc2)), 4),
        "pr_auc": round(float(average_precision_score(y_te, sc2)), 4),
        "best_tau": round(t2, 3),
    }

    robustness = {}
    for mode in ("clean", "no_img", "no_txt"):
        tm = _drop(abo_te, mode)
        for lbl, mdl, tau in (("C1", m1, t1), ("C2", m2, t2)):
            sc = mdl.predict_proba(tm[abo_feats])[:, 1]
            robustness[f"{mode}__{lbl}"] = {
                "f1": round(float(f1_score(y_te, (sc >= tau).astype(int), zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_te, sc)), 4),
            }
    hardness = {
        h: {"count": int((abo_te["hardness"] == h).sum()), "acc": round(float((p2[(abo_te["hardness"] == h).to_numpy()] == y_te[(abo_te["hardness"] == h).to_numpy()]).mean()), 4)}
        for h in sorted(abo_te["hardness"].unique())
    }
    return {"configs": res, "robustness": robustness, "hardness_C2": hardness}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shopee-csv", default="")
    ap.add_argument("--img-dir", default="")
    ap.add_argument("--pricerunner-parquet", default="")
    ap.add_argument("--abo-train-parquet", default="")
    ap.add_argument("--abo-test-parquet", default="")
    ap.add_argument("--promapen-test-parquet", default="")
    ap.add_argument("--out-dir", default="/kaggle/working/productmatch_deploy_v2")
    ap.add_argument("--img-model", default="convnext_small.fb_in22k_ft_in1k")
    ap.add_argument("--txt-model", default="intfloat/multilingual-e5-base")
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--emb-dim", type=int, default=512)
    ap.add_argument("--img-epochs", type=int, default=6)
    ap.add_argument("--txt-epochs", type=int, default=5)
    ap.add_argument("--img-batch", type=int, default=32)
    ap.add_argument("--txt-batch", type=int, default=64)
    ap.add_argument("--img-lr", type=float, default=1e-4)
    ap.add_argument("--txt-lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Auto-discover inputs under /kaggle/input/** when paths are omitted
    if not args.shopee_csv:
        args.shopee_csv = _auto_find("train.csv") or "/kaggle/input/shopee-product-matching/train.csv"
    if not args.img_dir:
        args.img_dir = str(Path(args.shopee_csv).parent / "train_images")
    if not args.pricerunner_parquet:
        args.pricerunner_parquet = _auto_find("pricerunner_folds.parquet")
    if not args.abo_train_parquet:
        args.abo_train_parquet = _auto_find("abo_train_pairs.parquet")
    if not args.abo_test_parquet:
        args.abo_test_parquet = _auto_find("abo_test_pairs.parquet")
    if not args.promapen_test_parquet:
        args.promapen_test_parquet = _auto_find("promapen_test_pairs.parquet")

    print("Discovered inputs:", {
        "shopee_csv": args.shopee_csv,
        "img_dir": args.img_dir,
        "pricerunner": args.pricerunner_parquet or "(none)",
        "abo_train": args.abo_train_parquet or "(none)",
        "abo_test": args.abo_test_parquet or "(none)",
        "promapen_test": args.promapen_test_parquet or "(none)",
    })

    seed_everything(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Data & Folds
    df = pd.read_csv(args.shopee_csv)
    df["title"] = df["title"].map(clean_text)
    df = make_folds(df, n_splits=5, seed=args.seed)
    parsed = [parse_attributes_dict(t) for t in df["title"]]
    for k in ("storage", "weight", "volume", "pack"):
        df[k] = [p[k] for p in parsed]
    df["tiers"] = ["|".join(sorted(p["tiers"])) for p in parsed]
    df["model_codes"] = ["|".join(sorted(p["model_codes"])) for p in parsed]
    df.to_parquet(out_dir / "train_folds.parquet", index=False)

    extra_txt_df = pd.read_parquet(args.pricerunner_parquet) if args.pricerunner_parquet and os.path.exists(args.pricerunner_parquet) else None

    # 2. Encoders (OOF 5-fold)
    oof_img = train_image_oof(df, args.img_dir, args, out_dir)
    oof_txt = train_text_oof(df, extra_txt_df, args, out_dir)

    # 3. TF-IDF
    w_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=25000, sublinear_tf=True)
    c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=25000, sublinear_tf=True)
    corpus = df["title"].tolist() + (extra_txt_df["title"].tolist() if extra_txt_df is not None else [])
    w_vec.fit(corpus); c_vec.fit(corpus)
    joblib.dump({"word": w_vec, "char": c_vec}, out_dir / "tfidf_vectorizers.joblib")
    E_tfidf = hstack([w_vec.transform(df["title"]), c_vec.transform(df["title"])]).tocsr()

    # 4. alpha-QE & candidate pairs
    folds = df["fold"].to_numpy()
    E_img_qe = alpha_qe_per_fold(oof_img, folds)
    E_txt_qe = alpha_qe_per_fold(oof_txt, folds)

    tr_parts = [build_fold_features(df, E_img_qe, E_txt_qe, E_tfidf, f) for f in (0, 1, 2)]
    tr_all = pd.concat(tr_parts, ignore_index=True)
    va_df = build_fold_features(df, E_img_qe, E_txt_qe, E_tfidf, 3)
    te_df = build_fold_features(df, E_img_qe, E_txt_qe, E_tfidf, 4)

    # 5. AA-HNM + Modality Dropout + 2-round Iterative Hard Mining LightGBM
    tr_s = apply_dropout(sample_aa_hnm(tr_all, seed=args.seed), 0.15, 0.15, seed=args.seed)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=args.seed)
    oof_p = np.zeros(len(tr_s), dtype=np.float32)
    for ti, vi in skf.split(tr_s, tr_s["label"]):
        m = lgb.LGBMClassifier(n_estimators=800, learning_rate=0.05, num_leaves=63, random_state=args.seed, verbose=-1)
        m.fit(tr_s.iloc[ti][FEATURE_COLS], tr_s.iloc[ti]["label"], sample_weight=tr_s.iloc[ti]["sample_weight"])
        oof_p[vi] = m.predict_proba(tr_s.iloc[vi][FEATURE_COLS])[:, 1]
    tr_s.loc[(tr_s["label"] == 0) & (oof_p > 0.5), "sample_weight"] *= 2.0

    reranker = lgb.LGBMClassifier(n_estimators=1200, learning_rate=0.03, num_leaves=63, random_state=args.seed, verbose=-1)
    reranker.fit(
        tr_s[FEATURE_COLS], tr_s["label"], sample_weight=tr_s["sample_weight"],
        eval_set=[(va_df[FEATURE_COLS], va_df["label"])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    reranker.booster_.save_model(str(out_dir / "lgb_reranker_best.txt"))

    # 6. Tune tau on Fold 3, Evaluate on Fold 4 (clean, no_img, no_txt)
    va_probs = reranker.predict_proba(va_df[FEATURE_COLS])[:, 1]
    va_sub = df[df["fold"] == 3]
    best_tau, best_val_f1 = 0.74, -1.0
    for tau in np.linspace(0.35, 0.85, 26):
        m = rowwise_f1_from_graph(va_df, va_probs, va_sub, float(tau), prune_conflicts=True)
        if m["rowwise_f1"] > best_val_f1:
            best_val_f1, best_tau = m["rowwise_f1"], float(tau)

    te_sub = df[df["fold"] == 4]
    report_metrics = {"val_f1_clean": best_val_f1, "best_tau": round(best_tau, 3), "test_fold4": {}}
    for mode in ("clean", "no_img", "no_txt"):
        te_m = apply_dropout(te_df, mode=None if mode == "clean" else mode)
        p = reranker.predict_proba(te_m[FEATURE_COLS])[:, 1]
        report_metrics["test_fold4"][mode] = rowwise_f1_from_graph(te_m, p, te_sub, best_tau, prune_conflicts=True)

    # 7. External dataset benchmarks (ABO-Matching + ProMaPen) if uploaded
    if args.abo_train_parquet and args.abo_test_parquet and os.path.exists(args.abo_train_parquet) and os.path.exists(args.abo_test_parquet):
        print("[Benchmark] Running ABO-Matching benchmark...")
        report_metrics["abo_benchmark"] = evaluate_abo_benchmark(args.abo_train_parquet, args.abo_test_parquet, seed=args.seed)

    if args.promapen_test_parquet and os.path.exists(args.promapen_test_parquet):
        print("[Benchmark] Running ProMaPen conflict-separation audit...")
        pm_te = pd.read_parquet(args.promapen_test_parquet)
        report_metrics["promapen_conflict_rate"] = {
            mt: round(float((g["num_conflict"] >= 1).mean()), 4)
            for mt, g in pm_te.groupby("match_type")
        }

    sys_cfg = {
        "img_model_name": args.img_model,
        "txt_model_name": args.txt_model,
        "img_size": args.img_size,
        "emb_dim": args.emb_dim,
        "feature_cols": FEATURE_COLS,
        "best_tau": round(best_tau, 3),
        "val_f1_clean": best_val_f1,
        "used_extra_pricerunner": extra_txt_df is not None,
    }
    (out_dir / "system_config.json").write_text(json.dumps(sys_cfg, indent=2), encoding="utf-8")
    (out_dir / "kaggle_metrics.json").write_text(json.dumps(report_metrics, indent=2), encoding="utf-8")

    md = [
        "# ProductMatch v2 — Báo cáo Huấn luyện & Kiểm thử Kaggle",
        f"- **Image Backbone:** `{args.img_model}` (`img_size={args.img_size}`)",
        f"- **Text Backbone:** `{args.txt_model}` (extra PriceRunner: `{extra_txt_df is not None}`)",
        f"- **Best tau (Fold 3):** `{best_tau:.3f}` | **Val F1 (clean):** `{best_val_f1:.4f}`",
        "",
        "## 1. Shopee Holdout Fold 4",
        "| Chế độ kiểm thử | Row-wise F1 | Precision | Recall |",
        "|---|---:|---:|---:|",
    ]
    for mode, m in report_metrics["test_fold4"].items():
        md.append(f"| `{mode}` | {m['rowwise_f1']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} |")

    if "abo_benchmark" in report_metrics:
        md += ["", "## 2. ABO-Matching Test (SigLIP2 768-d)", "| Cấu hình | P | R | F1 | ROC-AUC | PR-AUC | tau |", "|---|---:|---:|---:|---:|---:|---:|"]
        for k, m in report_metrics["abo_benchmark"]["configs"].items():
            md.append(f"| `{k}` | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['best_tau']:.3f} |")
        md += ["", "## 3. ABO Robustness (C1 vs C2)", "| Kịch bản | C1 F1 | C1 AUC | C2 F1 | C2 AUC |", "|---|---:|---:|---:|---:|"]
        rob = report_metrics["abo_benchmark"]["robustness"]
        for mode in ("clean", "no_img", "no_txt"):
            md.append(f"| `{mode}` | {rob[f'{mode}__C1']['f1']:.4f} | {rob[f'{mode}__C1']['roc_auc']:.4f} | {rob[f'{mode}__C2']['f1']:.4f} | {rob[f'{mode}__C2']['roc_auc']:.4f} |")

    if "promapen_conflict_rate" in report_metrics:
        md += ["", "## 4. ProMaPen Test Conflict Separation", "| Match Type | `num_conflict >= 1` |", "|---|---:|"]
        for mt, rate in report_metrics["promapen_conflict_rate"].items():
            md.append(f"| `{mt}` | {rate:.4f} |")

    (out_dir / "kaggle_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    # Zip deploy bundle
    zip_path = out_dir.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in out_dir.iterdir():
            zf.write(p, arcname=p.name)
    print(f"Packaged {zip_path}")


if __name__ == "__main__":
    main()
