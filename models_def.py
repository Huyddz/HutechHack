import ast
import re
import unicodedata
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from transformers import AutoConfig, AutoModel


def is_hf_siglip(model_name: str) -> bool:
    return "siglip" in model_name.lower() and "/" in model_name


def get_img_transform(model_name: str, img_size: int, norm_mean=None, norm_std=None):
    if norm_mean is None or norm_std is None:
        if is_hf_siglip(model_name):
            norm_mean, norm_std = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]
        else:
            norm_mean, norm_std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ])


class ShopeeImageNet(nn.Module):
    def __init__(self, model_name: str, emb_dim: int, pretrained: bool = False):
        super().__init__()
        self.is_hf_siglip = is_hf_siglip(model_name)
        if self.is_hf_siglip:
            base = AutoModel.from_pretrained(model_name) if pretrained else AutoModel.from_config(AutoConfig.from_pretrained(model_name))
            self.vision = base.vision_model
            in_features = self.vision.config.hidden_size
        else:
            self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
            in_features = self.backbone.num_features
        self.neck = nn.Sequential(
            nn.Linear(in_features, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
            nn.PReLU(),
        )

    @torch.no_grad()
    def extract(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.vision(pixel_values=x).pooler_output if self.is_hf_siglip else self.backbone(x)
        return F.normalize(self.neck(feats), dim=1)


class ShopeeTextNet(nn.Module):
    def __init__(self, model_name: str, emb_dim: int, pretrained: bool = False):
        super().__init__()
        if pretrained:
            self.encoder = AutoModel.from_pretrained(model_name)
        else:
            self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(model_name))
        hidden = self.encoder.config.hidden_size
        self.neck = nn.Sequential(
            nn.Linear(hidden, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
            nn.PReLU(),
        )

    @torch.no_grad()
    def extract(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).expand(out.size()).float()
        pooled = torch.sum(out * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
        return F.normalize(self.neck(pooled), dim=1)


UNIT_MAP = {
    "storage": {"tb": 1024.0, "gb": 1.0, "mb": 1 / 1024.0},
    "weight": {"kg": 1000.0, "g": 1.0, "gr": 1.0, "gram": 1.0, "mg": 0.001},
    "volume": {"l": 1000.0, "liter": 1000.0, "ml": 1.0},
    "pack": {"pcs": 1.0, "pc": 1.0, "pack": 1.0, "isi": 1.0, "box": 1.0},
}
TIERS = {"pro", "max", "plus", "ultra", "mini", "lite", "air", "se", "5g", "4g"}
UNIT_TOKENS = {u for d in UNIT_MAP.values() for u in d} | {"cm", "mm", "inch"}


def _strip_accents(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text)
    stripped = "".join(c for c in nfd if unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFC", stripped).replace("đ", "d").replace("Đ", "D")


_SEARCH_TYPO_FIXES = (
    (re.compile(r"\b(?:smart\s+watch|smartwacth|smartwach|smrtwatch)\b", re.I), "smartwatch"),
    (re.compile(r"\bpower\s+bank\b", re.I), "powerbank"),
    (re.compile(r"\bflash\s+disk\b", re.I), "flashdisk"),
    (re.compile(r"\bmemory\s+card\b", re.I), "memorycard"),
    (re.compile(r"\b(?:blutooth|bluethooth|bluetoth)\b", re.I), "bluetooth"),
    (re.compile(r"\b(?:hedset|haedset|headet)\b", re.I), "headset"),
    (re.compile(r"\b(?:chager|chargerr|carger)\b", re.I), "charger"),
)


def decode_bytes_literal(text: str) -> str:
    """Decode Shopee b\"...\" / b'...' byte-string literals back to clean UTF-8."""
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
    """Normalize mojibake byte literals, spacing variants, and common typos for retrieval."""
    s = decode_bytes_literal(text)
    for pat, repl in _SEARCH_TYPO_FIXES:
        s = pat.sub(repl, s)
    return re.sub(r"\s+", " ", s).strip()


def compare_num_sets(vals_u, vals_v, tol: float = 0.02) -> int:
    """Tri-state comparison over sets of numeric values: +1 if any pair matches, -1 if disjoint, 0 if missing."""
    su = [float(x) for x in (vals_u or ()) if x is not None and not (isinstance(x, float) and x != x)]
    sv = [float(x) for x in (vals_v or ()) if x is not None and not (isinstance(x, float) and x != x)]
    if not su or not sv:
        return 0
    for a in su:
        for b in sv:
            if abs(a - b) / max(abs(a), abs(b), 1e-9) <= tol:
                return 1
    return -1


def parse_attributes_dict(title: str) -> dict:
    if not title or not str(title).strip():
        return {
            "storage": None, "weight": None, "volume": None, "pack": None,
            "storage_all": [], "weight_all": [], "volume_all": [], "pack_all": [],
            "tiers": set(), "model_codes": set(),
        }
    clean = re.sub(
        r"(\d+(?:\.\d+)?)(gb|tb|mb|kg|gr|gram|g|ml|l|pcs|pc|pack|isi|box|cm|mm)\b",
        lambda m: m.group(0) if m.group(0) in ("4g", "5g") else f"{m.group(1)} {m.group(2)}",
        _strip_accents(str(title)).lower(),
    )
    res = {"storage": None, "weight": None, "volume": None, "pack": None}
    for k, umap in UNIT_MAP.items():
        pat = rf"(\d+(?:\.\d+)?)\s*({'|'.join(umap.keys())})\b"
        vals = sorted({
            round(float(m.group(1)) * umap[m.group(2)], 3)
            for m in re.finditer(pat, clean)
            if m.group(0) not in ("4g", "5g")
        })
        if vals:
            res[k] = vals[0]
            res[f"{k}_all"] = vals
        else:
            res[f"{k}_all"] = []

    tokens = re.findall(r"[a-z0-9\-]+", clean)
    res["tiers"] = {t for t in tokens if t in TIERS}
    res["model_codes"] = {
        t.replace("-", "")
        for t in tokens
        if any(c.isalpha() for c in t)
        and any(c.isdigit() for c in t)
        and len(t) >= 3
        and not any(t.endswith(u) for u in UNIT_TOKENS)
    }
    return res
