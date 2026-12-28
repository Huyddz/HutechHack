"""ProductMatch v4 Kaggle GPU Trainer — Short-Query Robustness + Hybrid ArcFace/InfoNCE.

Implements all 3 targeted upgrades in ONE self-contained Kaggle GPU run:
  - Stage 0: Compound/typo normalization, b"..." byte decoding, mutually-exclusive product_type
             head-noun extraction (+1 / 0 / -1 phi_type & type_conflict).
  - Stage 1: Retrain multilingual-e5-base with:
               * Short-Crop & Compound Augmentation (25% crop to 2-4 core tokens or split/merge compounds)
               * Hybrid Loss: L_arcface + lam_infonce * L_infonce (in-batch (short_crop, full_title))
               * Anti-forgetting differential LR (backbone 1.5e-5, neck/head 1e-3) + cosine warmup
               * Frozen pretrained E5 semantic anchor (s_txt_pretrained)
             Reuses img_model_fold0.pt + gallery_img_emb.npy from mounted productmatchv3 (fast!).
  - Stage 3: Retrain LightGBM + CatBoost ensemble reranker with:
               * New features: s_tfidf_word, s_tfidf_char (independently L2-normed [0, 1]),
                 dense_sparse_gap, q_len_tokens, q_token_coverage, phi_type, s_txt_pretrained
               * Short-Query Augmentation (positives + lexical-overlap hard negatives)
               * AA-HNM (40/40/20) + Modality Dropout (15%/15%) + 2-round IHM
  - Stage 4: Tune tau_by_mode & ensemble_w_lgb_by_mode on Fold 3, evaluate Fold 4 + short-query eval,
             rebuild Unified Gallery (Shopee + PriceRunner + ABO + ProMaPen), zip productmatch_deploy_v4.zip.
"""

import argparse
import ast
import json
import math
import os
import random
import re
import time
import unicodedata
import zipfile
from collections import defaultdict
from pathlib import Path

import faiss
import joblib
import lightgbm as lgb
import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import csr_matrix, hstack, load_npz, save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

FEATURE_COLS_V4 = [
    "s_img", "s_txt", "s_txt_pretrained",
    "s_tfidf_word", "s_tfidf_char", "dense_sparse_gap",
    "phash_dist", "s_prod", "s_diff",
    "img_gap", "img_z", "txt_gap", "txt_z",
    "q_len_tokens", "q_token_coverage",
    "phi_storage", "phi_weight", "phi_volume", "phi_pack", "phi_type",
    "code_jacc", "tier_conflict", "code_conflict", "type_conflict",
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
NOISE_WORDS = {"smart", "pro", "max", "mini", "plus", "ultra", "lite", "air", "apple", "samsung", "xiaomi", "sony", "hp", "original", "ori", "wireless", "bluetooth", "usb", "led", "new"}
COMPOUND_SPLITS = {
    "smartwatch": "smart watch", "smartband": "smart band", "smartphone": "smart phone",
    "smarttv": "smart tv", "powerbank": "power bank", "earbuds": "ear buds",
    "headphone": "head phone", "headset": "head set", "flashdisk": "flash disk",
    "memorycard": "memory card",
}
_SEARCH_TYPO_FIXES = (
    (re.compile(r"\b(?:smart\s+watch|smartwacth|smartwach|smrtwatch)\b", re.I), "smartwatch"),
    (re.compile(r"\bsmart\s+band\b", re.I), "smartband"),
    (re.compile(r"\bsmart\s+phone\b", re.I), "smartphone"),
    (re.compile(r"\bsmart\s+tv\b", re.I), "smarttv"),
    (re.compile(r"\bpower\s+bank\b", re.I), "powerbank"),
    (re.compile(r"\bear\s+buds\b", re.I), "earbuds"),
    (re.compile(r"\bhead\s+phone\b", re.I), "headphone"),
    (re.compile(r"\bhead\s+set\b", re.I), "headset"),
    (re.compile(r"\bflash\s+disk\b", re.I), "flashdisk"),
    (re.compile(r"\bmemory\s+card\b", re.I), "memorycard"),
    (re.compile(r"\b(?:blutooth|bluethooth|bluetoth)\b", re.I), "bluetooth"),
    (re.compile(r"\b(?:hedset|haedset|headet)\b", re.I), "headset"),
    (re.compile(r"\b(?:chager|chargerr|carger)\b", re.I), "charger"),
)
PRODUCT_TYPE_PATTERNS = (
    ("watch_strap", re.compile(r"\b(?:watch\s*strap|strap\s+pengganti|tali\s+jam|day\s+deo\s+dong\s+ho|watch\s+band)\b", re.I)),
    ("screen_protector", re.compile(r"\b(?:screen\s+guard|screen\s+protector|tempered\s+glass|anti\s+gores|kinh\s+cuong\s+luc|mieng\s+dan\s+man\s+hinh)\b", re.I)),
    ("accessory_case", re.compile(r"\b(?:case|casing|cover|flip\s+cover|softcase|hardcase|op\s+lung|bao\s+da|silicone\s+sleeve)\b", re.I)),
    ("accessory_holder", re.compile(r"\b(?:holder|bracket|mount|stand|tripod|gimbal|selfie\s+stick|tongsis|gia\s+do)\b", re.I)),
    ("accessory_cable", re.compile(r"\b(?:charger|charging|adapter|adaptor|cable|kabel|cap\s+sac|cu\s+sac|usb\s+hub|dongle)\b", re.I)),
    ("powerbank", re.compile(r"\b(?:powerbank|sac\s+du\s+phong)\b", re.I)),
    ("watch", re.compile(r"\b(?:smartwatch|smartband|jam\s+tangan|wristwatch|dong\s+ho|fitness\s+tracker|mi\s+band)\b", re.I)),
    ("audio", re.compile(r"\b(?:earbuds|earphone|headphone|headset|tws|speaker|microphone|mic\s+jepit|soundbar|tai\s+nghe|loa)\b", re.I)),
    ("phone", re.compile(r"\b(?:smartphone|iphone|handphone|mobile\s+phone|cell\s+phone|senior\s+phone|dien\s+thoai|phone)\b", re.I)),
    ("tablet", re.compile(r"\b(?:tablet|ipad|may\s+tinh\s+bang|kindle)\b", re.I)),
    ("laptop", re.compile(r"\b(?:laptop|notebook|macbook|chromebook|ultrabook)\b", re.I)),
    ("computer_peripheral", re.compile(r"\b(?:keyboard|keybord|mouse|webcam|ban\s+phim|chuot\s+may\s+tinh|mousepad)\b", re.I)),
    ("storage_media", re.compile(r"\b(?:flashdisk|memorycard|ssd|hdd|hard\s+drive|microsd|sd\s+card|the\s+nho|o\s+cung)\b", re.I)),
    ("camera", re.compile(r"\b(?:camera|kamera|dslr|mirrorless|may\s+anh|webcam|action\s+cam|gopro)\b", re.I)),
    ("tv", re.compile(r"\b(?:smarttv|television|led\s+tv|android\s+tv|tivi)\b", re.I)),
    ("printer", re.compile(r"\b(?:printer|scanner|toner|ink\s+cartridge|may\s+in)\b", re.I)),
    ("router", re.compile(r"\b(?:router|modem|wifi\s+extender|repeater|bo\s+phat\s+wifi)\b", re.I)),
    ("microwave", re.compile(r"\b(?:microwave|lo\s+vi\s+song)\b", re.I)),
    ("fridge", re.compile(r"\b(?:fridge|refrigerator|freezer|kulkas|tu\s+lanh)\b", re.I)),
    ("washer", re.compile(r"\b(?:washing\s+machine|washer|may\s+giat)\b", re.I)),
    ("vacuum", re.compile(r"\b(?:vacuum|may\s+hut\s+bui)\b", re.I)),
    ("cookware", re.compile(r"\b(?:rice\s+cooker|blender|kettle|toaster|air\s+fryer|mixer|coffee\s+maker|noi\s+com|am\s+sieu\s+toc)\b", re.I)),
    ("tools", re.compile(r"\b(?:screwdriver|obeng|drill|wrench|pliers|hammer|kunci|tua\s+vit|may\s+khoan|opening\s+tools)\b", re.I)),
    ("light", re.compile(r"\b(?:lamp|bulb|flashlight|lantern|den\s+led|den\s+pin|lampu)\b", re.I)),
    ("bag", re.compile(r"\b(?:backpack|handbag|duffel|tote\s+bag|sling\s+bag|tas|ransel|dompet|wallet|balo|tui\s+xach|vi\s+da)\b", re.I)),
    ("shoes", re.compile(r"\b(?:sneakers|sandals|boots|slippers|sepatu|sandal|giay|dep)\b", re.I)),
    ("apparel", re.compile(r"\b(?:t-shirt|shirt|dress|jacket|hoodie|jeans|gamis|kemeja|kaos|celana|baju|hijab|ao\s+thun|quan|vay)\b", re.I)),
    ("beauty", re.compile(r"\b(?:serum|sunscreen|moisturizer|moisturiser|lotion|shampoo|lipstick|powder|cleanser|perfume|parfum|kem\s+duong|son\s+moi|dau\s+goi|sua\s+rua\s+mat)\b", re.I)),
    ("baby", re.compile(r"\b(?:diaper|stroller|baby\s+towel|baby\s+blanket|popok|selimut\s+bayi|bim|xe\s+day\s+be|khan\s+tam\s+be)\b", re.I)),
    ("bottle", re.compile(r"\b(?:tumbler|thermos|water\s+bottle|flask|botol\s+minum|binh\s+giu\s+nhiet|binh\s+nuoc)\b", re.I)),
    ("supplement", re.compile(r"\b(?:whey|protein|vitamin|supplement|capsule|gummy|omega|collagen)\b", re.I)),
    ("food", re.compile(r"\b(?:coffee|kopi|chocolate|coklat|cokelat|tea|teh|snack|biskuit|biscuit|noodle|mie|luncheon|honey|madu|sauce|sambal|ca\s+phe|tra|banh)\b", re.I)),
    ("pet", re.compile(r"\b(?:dog\s+food|cat\s+food|pet\s+food|litter|collar|leash|kucing|anjing)\b", re.I)),
    ("toy", re.compile(r"\b(?:lego|puzzle|doll|action\s+figure|mainan|boneka|do\s+choi)\b", re.I)),
    ("stationery", re.compile(r"\b(?:notebook|pen|pencil|marker|binder|sticker|buku\s+tulis|pulpen|but)\b", re.I)),
)
_BYTE_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _auto_find(name: str, root: str = "/kaggle/input") -> str:
    p = Path(root)
    hits = sorted(p.rglob(name)) if p.exists() else []
    return str(hits[0]) if hits else ""


def strip_accents(text: str) -> str:
    return unicodedata.normalize("NFC", "".join(
        c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
    )).replace("đ", "d").replace("Đ", "D")


def decode_bytes_literal(text: str) -> str:
    if not isinstance(text, str):
        return ""
    s = text.strip()
    if len(s) >= 3 and s[0] == "b" and s[1] in ("'", '"') and s[-1] == s[1]:
        try:
            val = ast.literal_eval(s)
            if isinstance(val, (bytes, bytearray)):
                return val.decode("utf-8", errors="replace")
        except Exception:
            return s[2:-1]
    return text


def normalize_search_text(text: str) -> str:
    s = decode_bytes_literal(text)
    for pat, repl in _SEARCH_TYPO_FIXES:
        s = pat.sub(repl, s)
    return re.sub(r"\s+", " ", s).strip()


def extract_product_type(title: str) -> str | None:
    if not title or not str(title).strip():
        return None
    norm = strip_accents(normalize_search_text(title)).lower()
    for ptype, pat in PRODUCT_TYPE_PATTERNS:
        if pat.search(norm):
            return ptype
    return None


def parse_attrs(title: str) -> dict:
    norm = normalize_search_text(title)
    if not norm:
        return {"storage_all": [], "weight_all": [], "volume_all": [], "pack_all": [], "tiers": set(), "model_codes": set(), "product_type": None}
    clean = re.sub(
        r"(\d+(?:\.\d+)?)(gb|tb|mb|kg|gr|gram|g|ml|l|pcs|pc|pack|isi|box|cm|mm)\b",
        lambda m: m.group(0) if m.group(0) in ("4g", "5g") else f"{m.group(1)} {m.group(2)}",
        strip_accents(norm).lower(),
    )
    res = {}
    for k, umap in UNIT_MAP.items():
        pat = rf"(\d+(?:\.\d+)?)\s*({'|'.join(umap.keys())})\b"
        res[f"{k}_all"] = sorted({
            round(float(m.group(1)) * umap[m.group(2)], 3)
            for m in re.finditer(pat, clean) if m.group(0) not in ("4g", "5g")
        })
    toks = re.findall(r"[a-z0-9\-]+", clean)
    res["tiers"] = {t for t in toks if t in TIERS}
    res["model_codes"] = {
        t.replace("-", "") for t in toks
        if any(c.isalpha() for c in t) and any(c.isdigit() for c in t)
        and len(t) >= 3 and not any(t.endswith(u) for u in UNIT_TOKENS)
    }
    res["product_type"] = extract_product_type(norm)
    return res


def compare_num_sets(vu, vv, tol: float = 0.02) -> int:
    if not vu or not vv:
        return 0
    return 1 if any(abs(a - b) / max(abs(a), abs(b), 1e-9) <= tol for a in vu for b in vv) else -1


def compare_type(tu: str | None, tv: str | None) -> int:
    if not isinstance(tu, str) or not isinstance(tv, str) or not tu or not tv:
        return 0
    return 1 if tu == tv else -1


def tokenize_norm(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", strip_accents(normalize_search_text(text)).lower())


def make_short_crop(title: str, rng: random.Random) -> str:
    """Create a realistic 2-4 token query (keeping type/model tokens) with random compound split."""
    toks = tokenize_norm(title)
    if len(toks) <= 2:
        return " ".join(toks)
    k = rng.randint(2, min(4, len(toks)))
    # Prefer informative tokens (alphanumeric model codes, compound nouns, >=4 chars)
    scored = sorted(
        enumerate(toks),
        key=lambda it: (-(any(c.isdigit() for c in it[1]) or it[1] in COMPOUND_SPLITS), -len(it[1]), it[0]),
    )
    chosen = sorted(it[0] for it in scored[:k])
    out = []
    for idx in chosen:
        w = toks[idx]
        if w in COMPOUND_SPLITS and rng.random() < 0.45:
            out.append(COMPOUND_SPLITS[w])
        else:
            out.append(w)
    return " ".join(out)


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


def infonce_loss(z_a: torch.Tensor, z_b: torch.Tensor, temp: float = 0.07) -> torch.Tensor:
    logits = (F.normalize(z_a, dim=1) @ F.normalize(z_b, dim=1).t()) / temp
    target = torch.arange(logits.size(0), device=logits.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))


class TextBackboneNet(nn.Module):
    def __init__(self, model_name: str, emb_dim: int, pretrained: bool = True):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name) if pretrained else AutoModel.from_config(AutoConfig.from_pretrained(model_name))
        self.neck = nn.Sequential(
            nn.Linear(self.encoder.config.hidden_size, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
            nn.PReLU(),
        )

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).expand(out.size()).float()
        return self.neck((out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9))

    @torch.no_grad()
    def extract(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.forward(ids, mask), dim=1)


class DualTxtDS(Dataset):
    def __init__(self, titles: list[str], labels: np.ndarray, p_short: float = 0.25, seed: int = 42):
        self.titles, self.labels, self.p_short = titles, labels, p_short
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.titles)

    def __getitem__(self, i):
        full = self.titles[i]
        short = make_short_crop(full, self.rng) if self.rng.random() < self.p_short else full
        return full, short, int(self.labels[i])


def encode_text_list(model: TextBackboneNet, tok, titles: list[str], device: torch.device, batch_size: int = 256) -> np.ndarray:
    n = len(titles)
    dim = model.neck[0].out_features
    out = np.zeros((n, dim), dtype=np.float32)
    valid = sorted([i for i, t in enumerate(titles) if t.strip()], key=lambda i: len(titles[i]))
    model.eval()
    with torch.inference_mode():
        for s in range(0, len(valid), batch_size):
            idxs = valid[s : s + batch_size]
            enc = tok(["query: " + titles[i] for i in idxs], truncation=True, max_length=64, padding=True, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out[idxs] = model.extract(enc["input_ids"], enc["attention_mask"]).cpu().numpy().astype(np.float32)
    return out


def encode_pretrained_e5(model_name: str, titles: list[str], device: torch.device, batch_size: int = 256) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(model_name)
    enc_m = AutoModel.from_pretrained(model_name).to(device)
    enc_m.eval()
    n = len(titles)
    dim = enc_m.config.hidden_size
    out = np.zeros((n, dim), dtype=np.float32)
    valid = sorted([i for i, t in enumerate(titles) if t.strip()], key=lambda i: len(titles[i]))
    with torch.inference_mode():
        for s in range(0, len(valid), batch_size):
            idxs = valid[s : s + batch_size]
            enc = tok(["query: " + titles[i] for i in idxs], truncation=True, max_length=64, padding=True, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                h = enc_m(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1).expand(h.size()).float()
                out[idxs] = F.normalize((h * m).sum(1) / m.sum(1).clamp(min=1e-9), dim=1).cpu().numpy().astype(np.float32)
    del enc_m
    torch.cuda.empty_cache()
    return out


def train_text_v4(sh_df: pd.DataFrame, pr_df: pd.DataFrame | None, args, out_dir: Path) -> tuple[np.ndarray, TextBackboneNet]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.txt_model)
    sh_titles = sh_df["title_normalized"].tolist()
    sh_grps = "sh_" + sh_df["label_group"].astype(str)
    sh_folds = sh_df["fold"].to_numpy()
    oof = np.zeros((len(sh_df), args.emb_dim), dtype=np.float32)

    def _collate(batch):
        fulls, shorts, ys = zip(*batch)
        ef = tok(["query: " + x for x in fulls], truncation=True, max_length=64, padding=True, return_tensors="pt")
        es = tok(["query: " + x for x in shorts], truncation=True, max_length=64, padding=True, return_tensors="pt")
        return ef, es, torch.tensor(ys, dtype=torch.long)

    fold0_model = None
    for fold in sorted(np.unique(sh_folds)):
        tr_t = [t for t, f in zip(sh_titles, sh_folds) if f != fold]
        tr_g = sh_grps[sh_folds != fold].tolist()
        if pr_df is not None:
            sub = pr_df[(pr_df["fold"] != fold) & (pr_df["group_size"] >= 2)]
            tr_t.extend(sub["title_normalized"].tolist())
            tr_g.extend(sub["label_group"].astype(str).tolist())
        y_tr, _ = pd.factorize(pd.Series(tr_g))

        model = TextBackboneNet(args.txt_model, args.emb_dim, pretrained=True).to(device)
        head = SubCenterArcFace(args.emb_dim, int(y_tr.max() + 1)).to(device)
        # Differential LR to reduce catastrophic forgetting of pretrained E5 semantics
        opt = torch.optim.AdamW([
            {"params": model.encoder.parameters(), "lr": args.backbone_lr, "weight_decay": 1e-4},
            {"params": list(model.neck.parameters()) + list(head.parameters()), "lr": args.head_lr, "weight_decay": 1e-4},
        ])
        ds = DualTxtDS(tr_t, y_tr, p_short=args.p_short_crop, seed=args.seed + fold)
        dl = DataLoader(ds, batch_size=args.txt_batch, shuffle=True, collate_fn=_collate, drop_last=True)
        total_steps = max(1, len(dl) * args.txt_epochs)
        sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        print(f"[E5 v4 Fold {fold}] rows={len(tr_t):,} ep={args.txt_epochs} blr={args.backbone_lr} hlr={args.head_lr} lam_nce={args.lam_infonce}", flush=True)
        for ep in range(args.txt_epochs):
            model.train(); head.train()
            ls_af, ls_nce = [], []
            for ef, es, y in dl:
                y = y.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    zf = model(ef["input_ids"].to(device), ef["attention_mask"].to(device))
                    zs = model(es["input_ids"].to(device), es["attention_mask"].to(device))
                    l_af = head(zf, y)
                    l_nce = infonce_loss(zs, zf, temp=0.07)
                    loss = l_af + args.lam_infonce * l_nce
                scaler.scale(loss).backward()
                scaler.step(opt); scaler.update(); sched.step()
                ls_af.append(float(l_af.item())); ls_nce.append(float(l_nce.item()))
            print(f"  ep {ep+1}/{args.txt_epochs} arcface={np.mean(ls_af):.4f} infonce={np.mean(ls_nce):.4f}", flush=True)

        va_m = sh_folds == fold
        va_titles = [t for t, m in zip(sh_titles, va_m) if m]
        oof[va_m] = encode_text_list(model, tok, va_titles, device, batch_size=args.txt_batch * 2)
        if fold == 0:
            torch.save({**model.state_dict(), "head.weight": head.weight.detach().cpu()}, out_dir / "txt_model_fold0.pt")
            fold0_model = model
        else:
            del model, head
            torch.cuda.empty_cache()

    np.save(out_dir / "oof_txt_emb.npy", oof)
    return oof, fold0_model


def build_pair_features_v4(
    sh_df: pd.DataFrame, E_img: np.ndarray, E_txt: np.ndarray, E_pre: np.ndarray | None,
    W_tf: csr_matrix, C_tf: csr_matrix, fold: int, k_top: int = 50,
    short_aug_ratio: float = 0.0, seed: int = 42,
) -> pd.DataFrame:
    g_idx = np.where(sh_df["fold"].to_numpy() == fold)[0]
    Ei, Et = E_img[g_idx], E_txt[g_idx]
    Ep = E_pre[g_idx] if E_pre is not None else None
    Wf, Cf = W_tf[g_idx], C_tf[g_idx]
    titles = sh_df["title_normalized"].iloc[g_idx].tolist()
    phashes = sh_df["image_phash"].iloc[g_idx].fillna("").astype(str).tolist()
    grps = sh_df["label_group"].iloc[g_idx].to_numpy()
    attrs = [parse_attrs(t) for t in titles]
    tok_sets = [set(tokenize_norm(t)) for t in titles]
    n = len(g_idx); ke = min(k_top + 1, n)

    ii = faiss.IndexFlatIP(Ei.shape[1]); ii.add(Ei); sim_i, nbr_i = ii.search(Ei, ke)
    it = faiss.IndexFlatIP(Et.shape[1]); it.add(Et); sim_t, nbr_t = it.search(Et, ke)
    im, ime, ist = sim_i[:, 1:].max(axis=1), sim_i[:, 1:].mean(axis=1), sim_i[:, 1:].std(axis=1)
    tm, tme, tst = sim_t[:, 1:].max(axis=1), sim_t[:, 1:].mean(axis=1), sim_t[:, 1:].std(axis=1)

    us, vs, q_texts = [], [], []
    for u in range(n):
        cands = (set(nbr_i[u].tolist()) | set(nbr_t[u].tolist())) - {u, -1}
        for v in cands:
            us.append(u); vs.append(v); q_texts.append(titles[u])

    def _row_feats(u_list, v_list, q_list, is_short_flag):
        ua = np.array(u_list, dtype=np.int32)
        va = np.array(v_list, dtype=np.int32)
        si = np.einsum("ij,ij->i", Ei[ua], Ei[va])
        st = np.einsum("ij,ij->i", Et[ua], Et[va])
        sp = np.einsum("ij,ij->i", Ep[ua], Ep[va]) if Ep is not None else st
        sw = np.clip(np.asarray(Wf[ua].multiply(Wf[va]).sum(axis=1)).ravel(), 0.0, 1.0).astype(np.float32)
        sc = np.clip(np.asarray(Cf[ua].multiply(Cf[va]).sum(axis=1)).ravel(), 0.0, 1.0).astype(np.float32)
        tf_norm = 0.5 * (sw + sc)

        qlen = np.empty(len(ua), dtype=np.float32)
        qcov = np.empty(len(ua), dtype=np.float32)
        ps = np.empty(len(ua), dtype=np.int8); pw = np.empty(len(ua), dtype=np.int8)
        pv = np.empty(len(ua), dtype=np.int8); pp = np.empty(len(ua), dtype=np.int8)
        pt = np.empty(len(ua), dtype=np.int8); tc = np.empty(len(ua), dtype=np.int8)
        cc = np.empty(len(ua), dtype=np.int8); cj = np.empty(len(ua), dtype=np.float32)
        h_arr = np.array([int(x, 16) if x else 0 for x in phashes], dtype=np.uint64)
        hv = np.array([bool(x) for x in phashes], dtype=bool)
        hd = _BYTE_POPCOUNT[(h_arr[ua] ^ h_arr[va]).view(np.uint8).reshape(len(ua), 8)].sum(axis=1).astype(np.float32)
        hd[~(hv[ua] & hv[va])] = 64.0

        for k, (u, v, qt) in enumerate(zip(u_list, v_list, q_list)):
            au = attrs[u] if not is_short_flag else parse_attrs(qt)
            av = attrs[v]
            qtoks = tokenize_norm(qt)
            qlen[k] = len(qtoks)
            qs = set(qtoks)
            qcov[k] = (len(qs & tok_sets[v]) / len(qs)) if qs else 0.0
            ps[k] = compare_num_sets(au["storage_all"], av["storage_all"])
            pw[k] = compare_num_sets(au["weight_all"], av["weight_all"])
            pv[k] = compare_num_sets(au["volume_all"], av["volume_all"])
            pp[k] = compare_num_sets(au["pack_all"], av["pack_all"])
            pt[k] = compare_type(au["product_type"], av["product_type"])
            tu, tv = au["tiers"], av["tiers"]
            tc[k] = int(bool(tu) and bool(tv) and tu != tv)
            cu, cv = au["model_codes"], av["model_codes"]
            j = len(cu & cv) / len(cu | cv) if (cu or cv) else 0.0
            cj[k] = j
            cc[k] = int(bool(cu) and bool(cv) and j == 0.0)

        tconf = (pt == -1).astype(np.int8)
        n_match = ((ps == 1).astype(int) + (pw == 1).astype(int) + (pv == 1).astype(int) + (pp == 1).astype(int) + (pt == 1).astype(int) + (cj > 0).astype(int))
        n_conf = ((ps == -1).astype(int) + (pw == -1).astype(int) + (pv == -1).astype(int) + (pp == -1).astype(int) + tc + cc + tconf)
        return pd.DataFrame({
            "u": g_idx[ua], "v": g_idx[va], "label": (grps[ua] == grps[va]).astype(np.int8),
            "s_img": np.nan if is_short_flag else si,
            "s_txt": st, "s_txt_pretrained": sp,
            "s_tfidf_word": sw, "s_tfidf_char": sc, "dense_sparse_gap": st - tf_norm,
            "phash_dist": np.nan if is_short_flag else hd,
            "s_prod": np.nan if is_short_flag else (si * st),
            "s_diff": np.nan if is_short_flag else np.abs(si - st),
            "img_gap": np.nan if is_short_flag else (im[ua] - si),
            "img_z": np.nan if is_short_flag else ((si - ime[ua]) / (ist[ua] + 1e-6)),
            "txt_gap": tm[ua] - st, "txt_z": (st - tme[ua]) / (tst[ua] + 1e-6),
            "q_len_tokens": qlen, "q_token_coverage": qcov,
            "phi_storage": ps, "phi_weight": pw, "phi_volume": pv, "phi_pack": pp, "phi_type": pt,
            "code_jacc": cj, "tier_conflict": tc, "code_conflict": cc, "type_conflict": tconf,
            "num_match": n_match, "num_conflict": n_conf,
            "is_img_missing": int(is_short_flag), "is_txt_missing": 0,
        })

    base = _row_feats(us, vs, q_texts, is_short_flag=False)
    if short_aug_ratio <= 0:
        return base

    # Asymmetric short-query augmentation: positives + lexical-overlap hard negatives
    rng = random.Random(seed + fold)
    grp_to_idxs = defaultdict(list)
    noise_to_idxs = defaultdict(list)
    for i in range(n):
        grp_to_idxs[grps[i]].append(i)
        for nw in (tok_sets[i] & NOISE_WORDS):
            noise_to_idxs[nw].append(i)
    target = int(len(base) * short_aug_ratio * 0.25)
    su, sv, sq = [], [], []
    anchors = [i for i in range(n) if len(grp_to_idxs[grps[i]]) >= 2 and attrs[i]["product_type"] is not None]
    rng.shuffle(anchors)
    for u in anchors:
        if len(su) >= target:
            break
        crop = make_short_crop(titles[u], rng)
        pos_cands = [x for x in grp_to_idxs[grps[u]] if x != u]
        if pos_cands:
            su.append(u); sv.append(rng.choice(pos_cands)); sq.append(crop)
        shared = list(tok_sets[u] & NOISE_WORDS)
        if shared:
            pool = noise_to_idxs[rng.choice(shared)]
            for _ in range(5):
                neg = rng.choice(pool)
                if grps[neg] != grps[u] and attrs[neg]["product_type"] not in (None, attrs[u]["product_type"]):
                    su.append(u); sv.append(neg); sq.append(crop)
                    break
    if not su:
        return base
    return pd.concat([base, _row_feats(su, sv, sq, is_short_flag=True)], ignore_index=True)


def apply_dropout(df: pd.DataFrame, p_img: float = 0.15, p_txt: float = 0.15, seed: int = 42, mode: str | None = None) -> pd.DataFrame:
    out = df.copy()
    if mode == "no_img":
        out.loc[:, ["s_img", "phash_dist", "img_gap", "img_z", "s_prod", "s_diff"]] = np.nan
        out.loc[:, "is_img_missing"] = 1
        return out
    if mode == "no_txt":
        out.loc[:, ["s_txt", "s_txt_pretrained", "s_tfidf_word", "s_tfidf_char", "dense_sparse_gap", "txt_gap", "txt_z", "s_prod", "s_diff"]] = np.nan
        out.loc[:, "is_txt_missing"] = 1
        return out
    r = np.random.default_rng(seed).random(len(out))
    mi, mt = r < p_img, (r >= p_img) & (r < p_img + p_txt)
    out.loc[mi, ["s_img", "phash_dist", "img_gap", "img_z", "s_prod", "s_diff"]] = np.nan; out.loc[mi, "is_img_missing"] = 1
    out.loc[mt, ["s_txt", "s_txt_pretrained", "s_tfidf_word", "s_tfidf_char", "dense_sparse_gap", "txt_gap", "txt_z", "s_prod", "s_diff"]] = np.nan; out.loc[mt, "is_txt_missing"] = 1
    return out


def sample_aa_hnm(df: pd.DataFrame, lam: float = 0.5, neg_pos_ratio: int = 5, beta: float = 1.5, seed: int = 42) -> pd.DataFrame:
    pos, neg = df[df["label"] == 1].copy(), df[df["label"] == 0].copy()
    neg["hardness"] = 0.5 * (neg["s_img"].fillna(neg["s_txt"]) + neg["s_txt"]) + lam * (neg["num_conflict"] >= 1).astype(float)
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


def eval_graph(df_pairs: pd.DataFrame, probs: np.ndarray, sub_df: pd.DataFrame, tau: float, tau_soft: float = 0.35) -> dict:
    pids = sub_df["posting_id"].tolist()
    grp_map = sub_df.groupby("label_group")["posting_id"].apply(set).to_dict()
    true_g = {r.posting_id: grp_map[r.label_group] for r in sub_df.itertuples()}
    idx_to_pid = {i: p for i, p in zip(sub_df.index.tolist(), pids)}
    G = nx.Graph(); G.add_nodes_from(pids)
    sym, conflicts, adj = {}, set(), {p: [] for p in pids}
    for u, v, sc, nc in zip(df_pairs["u"].to_numpy(), df_pairs["v"].to_numpy(), probs, df_pairs["num_conflict"].to_numpy()):
        pu, pv = idx_to_pid.get(int(u)), idx_to_pid.get(int(v))
        if not pu or not pv or pu == pv: continue
        pair = (pu, pv) if pu < pv else (pv, pu)
        sym.setdefault(pair, []).append(float(sc))
        if nc >= 1: conflicts.add(pair)
    for (pu, pv), vals in sym.items():
        ps = float(np.mean(vals))
        adj[pu].append((pv, ps)); adj[pv].append((pu, ps))
        if ps >= tau: G.add_edge(pu, pv, weight=ps)
    for comp in list(nx.connected_components(G)):
        if len(comp) < 2: continue
        nodes = sorted(comp); subG = G.subgraph(nodes).copy()
        for a, b in [(nodes[i], nodes[j]) for i in range(len(nodes)) for j in range(i + 1, len(nodes)) if (nodes[i], nodes[j]) in conflicts]:
            while nx.has_path(subG, a, b):
                path = nx.shortest_path(subG, a, b)
                weak = min(((path[i], path[i + 1]) for i in range(len(path) - 1)), key=lambda e: subG[e[0]][e[1]]["weight"])
                subG.remove_edge(*weak)
                if G.has_edge(*weak): G.remove_edge(*weak)
    for pid in [p for p in pids if G.degree(p) == 0]:
        for nbr, ps in sorted(adj[pid], key=lambda x: x[1], reverse=True):
            if ps < tau_soft: break
            comp = nx.node_connected_component(G, nbr)
            if not any(((pid, x) if pid < x else (x, pid)) in conflicts for x in comp):
                G.add_edge(pid, nbr, weight=ps); break
    pred_g = {p: c for c in nx.connected_components(G) for p in c}
    f1s = [(2.0 * len(true_g[p] & (pred_g.get(p, {p}) | {p}))) / (len(true_g[p]) + len(pred_g.get(p, {p}) | {p})) for p in pids]
    tp = fp = fn = 0
    for pid in pids:
        ti, pi = true_g[pid], pred_g.get(pid, {pid}) | {pid}
        for o in pi:
            if o > pid: tp += int(o in ti); fp += int(o not in ti)
        for o in ti:
            if o > pid and o not in pi: fn += 1
    return {"rowwise_f1": round(float(np.mean(f1s)), 4), "precision": round(tp / max(tp + fp, 1), 4), "recall": round(tp / max(tp + fn, 1), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3-dir", default="")
    ap.add_argument("--pricerunner-parquet", default="")
    ap.add_argument("--short-eval-parquet", default="")
    ap.add_argument("--out-dir", default="/kaggle/working/productmatch_deploy_v4")
    ap.add_argument("--txt-model", default="intfloat/multilingual-e5-base")
    ap.add_argument("--emb-dim", type=int, default=512)
    ap.add_argument("--k-top", type=int, default=50)
    ap.add_argument("--txt-epochs", type=int, default=4)
    ap.add_argument("--txt-batch", type=int, default=64)
    ap.add_argument("--backbone-lr", type=float, default=1.5e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--lam-infonce", type=float, default=0.4)
    ap.add_argument("--p-short-crop", type=float, default=0.25)
    ap.add_argument("--no-pretrained-anchor", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    v3_dir = Path(args.v3_dir) if args.v3_dir else Path(_auto_find("system_config.json")).parent
    pr_path = args.pricerunner_parquet or _auto_find("pricerunner_folds.parquet")
    se_path = args.short_eval_parquet or _auto_find("short_query_eval_pairs.parquet")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    v3_cfg = json.loads((v3_dir / "system_config.json").read_text(encoding="utf-8"))
    sh_df = pd.read_parquet(v3_dir / "train_folds.parquet").reset_index(drop=True)
    sh_df["title_normalized"] = [normalize_search_text(t) for t in sh_df["title"].fillna("")]
    E_img = np.load(v3_dir / "oof_img_emb.npy").astype(np.float32)

    pr_df = None
    if pr_path and os.path.exists(pr_path):
        pr_df = pd.read_parquet(pr_path)
        pr_df["title_normalized"] = [normalize_search_text(t) for t in pr_df["title"].fillna("")]

    # 1. Stage 1: Retrain E5-Base (Hybrid ArcFace + InfoNCE + Short-Crop + Differential LR)
    oof_txt, fold0_txt = train_text_v4(sh_df, pr_df, args, out_dir)
    E_pre = None if args.no_pretrained_anchor else encode_pretrained_e5(args.txt_model, sh_df["title_normalized"].tolist(), device)

    # 2. Fit separate word & char-wb TF-IDF (independently L2-normalized -> [0, 1])
    w_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=25000, sublinear_tf=True)
    c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=25000, sublinear_tf=True)
    corpus = sh_df["title_normalized"].tolist() + (pr_df["title_normalized"].tolist() if pr_df is not None else [])
    w_vec.fit(corpus); c_vec.fit(corpus)
    joblib.dump({"word": w_vec, "char": c_vec}, out_dir / "tfidf_vectorizers.joblib")
    W_sh = w_vec.transform(sh_df["title_normalized"]).tocsr()
    C_sh = c_vec.transform(sh_df["title_normalized"]).tocsr()

    # 3. Stage 3: Build features + Short-Query Augmentation + AA-HNM + Modality Dropout + IHM
    tr_all = pd.concat([
        build_pair_features_v4(sh_df, E_img, oof_txt, E_pre, W_sh, C_sh, f, k_top=args.k_top, short_aug_ratio=0.20, seed=args.seed)
        for f in (0, 1, 2)
    ], ignore_index=True)
    va_df = build_pair_features_v4(sh_df, E_img, oof_txt, E_pre, W_sh, C_sh, 3, k_top=args.k_top, short_aug_ratio=0.0)
    te_df = build_pair_features_v4(sh_df, E_img, oof_txt, E_pre, W_sh, C_sh, 4, k_top=args.k_top, short_aug_ratio=0.0)

    tr_s = apply_dropout(sample_aa_hnm(tr_all, seed=args.seed), 0.15, 0.15, seed=args.seed)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=args.seed)
    oof_p = np.zeros(len(tr_s), dtype=np.float32)
    for ti, vi in skf.split(tr_s, tr_s["label"]):
        m = lgb.LGBMClassifier(n_estimators=800, learning_rate=0.05, num_leaves=63, random_state=args.seed, verbose=-1)
        m.fit(tr_s.iloc[ti][FEATURE_COLS_V4], tr_s.iloc[ti]["label"], sample_weight=tr_s.iloc[ti]["sample_weight"])
        oof_p[vi] = m.predict_proba(tr_s.iloc[vi][FEATURE_COLS_V4])[:, 1]
    tr_s.loc[(tr_s["label"] == 0) & (oof_p > 0.5), "sample_weight"] *= 2.0

    lgb_m = lgb.LGBMClassifier(n_estimators=1200, learning_rate=0.03, num_leaves=63, random_state=args.seed, verbose=-1)
    lgb_m.fit(tr_s[FEATURE_COLS_V4], tr_s["label"], sample_weight=tr_s["sample_weight"], eval_set=[(va_df[FEATURE_COLS_V4], va_df["label"])], callbacks=[lgb.early_stopping(50, verbose=False)])
    lgb_m.booster_.save_model(str(out_dir / "lgb_reranker_best.txt"))

    from catboost import CatBoostClassifier
    cb_m = CatBoostClassifier(iterations=1200, learning_rate=0.05, depth=6, random_seed=args.seed, verbose=False)
    cb_m.fit(tr_s[FEATURE_COLS_V4], tr_s["label"], sample_weight=tr_s["sample_weight"], eval_set=(va_df[FEATURE_COLS_V4], va_df["label"]), early_stopping_rounds=50, verbose=False)
    cb_m.save_model(str(out_dir / "cb_reranker_best.cbm"))

    # 4. Stage 4: Tune adaptive ensemble weights & tau_by_mode on Fold 3, evaluate Fold 4
    va_sub, te_sub = sh_df[sh_df["fold"] == 3], sh_df[sh_df["fold"] == 4]
    tau_by_mode, w_by_mode, test_fold4, val_f1s = {}, {}, {}, {}
    for mode in ("clean", "no_img", "no_txt"):
        vm = apply_dropout(va_df, mode=None if mode == "clean" else mode)
        tm = apply_dropout(te_df, mode=None if mode == "clean" else mode)
        vl, vc = lgb_m.predict_proba(vm[FEATURE_COLS_V4])[:, 1], cb_m.predict_proba(vm[FEATURE_COLS_V4])[:, 1]
        tl, tc = lgb_m.predict_proba(tm[FEATURE_COLS_V4])[:, 1], cb_m.predict_proba(tm[FEATURE_COLS_V4])[:, 1]
        best = (-1.0, 0.75, 0.5)
        for wl in (0.6, 0.4, 0.2, 0.0):
            vp = wl * vl + (1.0 - wl) * vc
            for tau in np.linspace(0.35, 0.90, 12):
                m = eval_graph(vm, vp, va_sub, float(tau))
                if m["rowwise_f1"] > best[0]:
                    best = (m["rowwise_f1"], float(tau), float(wl))
        val_f1s[mode], tau_by_mode[mode], w_by_mode[mode] = best[0], round(best[1], 3), best[2]
        test_fold4[mode] = eval_graph(tm, best[2] * tl + (1.0 - best[2]) * tc, te_sub, best[1])

    # 5. Evaluate short-query benchmark if mounted
    short_eval_metrics = None
    if se_path and os.path.exists(se_path):
        se_df = pd.read_parquet(se_path)
        tok = AutoTokenizer.from_pretrained(args.txt_model)
        eq = encode_text_list(fold0_txt, tok, [normalize_search_text(t) for t in se_df["query_text"]], device)
        ec = encode_text_list(fold0_txt, tok, [normalize_search_text(t) for t in se_df["candidate_text"]], device)
        st = np.einsum("ij,ij->i", eq, ec)
        if not args.no_pretrained_anchor:
            pq = encode_pretrained_e5(args.txt_model, [normalize_search_text(t) for t in se_df["query_text"]], device)
            pc = encode_pretrained_e5(args.txt_model, [normalize_search_text(t) for t in se_df["candidate_text"]], device)
            sp = np.einsum("ij,ij->i", pq, pc)
        else:
            sp = st
        sw = np.clip(np.asarray(w_vec.transform(se_df["query_text"]).multiply(w_vec.transform(se_df["candidate_text"])).sum(axis=1)).ravel(), 0, 1)
        sc = np.clip(np.asarray(c_vec.transform(se_df["query_text"]).multiply(c_vec.transform(se_df["candidate_text"])).sum(axis=1)).ravel(), 0, 1)
        tf_n = 0.5 * (sw + sc)
        rows = []
        for k, r in enumerate(se_df.itertuples(index=False)):
            aq, ac = parse_attrs(r.query_text), parse_attrs(r.candidate_text)
            qtoks = tokenize_norm(r.query_text); cset = set(tokenize_norm(r.candidate_text))
            ps = compare_num_sets(aq["storage_all"], ac["storage_all"])
            pw = compare_num_sets(aq["weight_all"], ac["weight_all"])
            pv = compare_num_sets(aq["volume_all"], ac["volume_all"])
            pp = compare_num_sets(aq["pack_all"], ac["pack_all"])
            pt = compare_type(aq["product_type"], ac["product_type"])
            tc = int(bool(aq["tiers"]) and bool(ac["tiers"]) and aq["tiers"] != ac["tiers"])
            cu, cv = aq["model_codes"], ac["model_codes"]
            cj = len(cu & cv) / len(cu | cv) if (cu or cv) else 0.0
            cc = int(bool(cu) and bool(cv) and cj == 0.0)
            rows.append({
                "s_img": np.nan, "s_txt": st[k], "s_txt_pretrained": sp[k],
                "s_tfidf_word": sw[k], "s_tfidf_char": sc[k], "dense_sparse_gap": st[k] - tf_n[k],
                "phash_dist": np.nan, "s_prod": np.nan, "s_diff": np.nan,
                "img_gap": np.nan, "img_z": np.nan, "txt_gap": 0.0, "txt_z": 0.0,
                "q_len_tokens": len(qtoks), "q_token_coverage": len(set(qtoks) & cset) / max(len(set(qtoks)), 1),
                "phi_storage": ps, "phi_weight": pw, "phi_volume": pv, "phi_pack": pp, "phi_type": pt,
                "code_jacc": cj, "tier_conflict": tc, "code_conflict": cc, "type_conflict": int(pt == -1),
                "num_match": sum(x == 1 for x in (ps, pw, pv, pp, pt)) + int(cj > 0),
                "num_conflict": sum(x == -1 for x in (ps, pw, pv, pp, pt)) + tc + cc,
                "is_img_missing": 1, "is_txt_missing": 0,
            })
        sf = pd.DataFrame(rows)[FEATURE_COLS_V4]
        wl = w_by_mode["no_img"]
        probs = wl * lgb_m.predict_proba(sf)[:, 1] + (1.0 - wl) * cb_m.predict_proba(sf)[:, 1]
        y_true = se_df["label"].to_numpy()
        preds = ((probs >= tau_by_mode["no_img"]) & (sf["num_conflict"].to_numpy() == 0)).astype(int)
        short_eval_metrics = {
            "count": int(len(se_df)),
            "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
            "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
            "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        }

    # 6. Rebuild unified gallery text embeddings + separate word/char TF-IDF matrices
    gal_df = pd.read_parquet(v3_dir / "gallery.parquet")
    gal_titles = [normalize_search_text(t) for t in gal_df["title"].fillna("")]
    gal_df["title_normalized"] = gal_titles
    gal_df["product_type"] = [extract_product_type(t) or "" for t in gal_titles]
    tok = AutoTokenizer.from_pretrained(args.txt_model)
    gal_txt = encode_text_list(fold0_txt, tok, gal_titles, device, batch_size=256)
    np.save(out_dir / "gallery_txt_emb.npy", gal_txt)
    idx_t = faiss.IndexFlatIP(args.emb_dim); idx_t.add(gal_txt)
    faiss.write_index(idx_t, str(out_dir / "gallery_txt.faiss"))
    save_npz(out_dir / "gallery_tfidf_word.npz", w_vec.transform(gal_titles).tocsr())
    save_npz(out_dir / "gallery_tfidf_char.npz", c_vec.transform(gal_titles).tocsr())
    gal_df.to_parquet(out_dir / "gallery.parquet", index=False)

    # Copy reusable image assets from v3
    for fn in ("img_model_fold0.pt", "gallery_img_emb.npy", "gallery_img.faiss", "oof_img_emb.npy", "train_folds.parquet"):
        src_p = v3_dir / fn
        if src_p.exists():
            (out_dir / fn).write_bytes(src_p.read_bytes())

    cfg_v4 = {
        **v3_cfg,
        "feature_cols": FEATURE_COLS_V4,
        "best_tau": tau_by_mode["clean"],
        "tau_by_mode": tau_by_mode,
        "ensemble_w_lgb_by_mode": w_by_mode,
        "val_f1_clean": val_f1s["clean"],
        "version": "v4_short_query",
        "use_pretrained_anchor": not args.no_pretrained_anchor,
        "separate_tfidf": True,
        "lam_infonce": args.lam_infonce,
    }
    (out_dir / "system_config.json").write_text(json.dumps(cfg_v4, indent=2), encoding="utf-8")
    metrics = {"val_f1": val_f1s, "tau_by_mode": tau_by_mode, "ensemble_w_lgb_by_mode": w_by_mode, "test_fold4": test_fold4, "short_query_eval": short_eval_metrics}
    (out_dir / "kaggle_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)

    zip_path = out_dir.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
        for p in out_dir.iterdir():
            zf.write(p, arcname=p.name)
    print(f"Packaged {zip_path}", flush=True)


if __name__ == "__main__":
    main()
