import re
import unicodedata
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel


class ShopeeImageNet(nn.Module):
    def __init__(self, model_name: str, emb_dim: int):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
        in_features = self.backbone.num_features
        self.neck = nn.Sequential(
            nn.Linear(in_features, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
            nn.PReLU(),
        )

    @torch.no_grad()
    def extract(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.neck(self.backbone(x)), dim=1)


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


def parse_attributes_dict(title: str) -> dict:
    if not title or not str(title).strip():
        return {"storage": None, "weight": None, "volume": None, "pack": None, "tiers": set(), "model_codes": set()}
    clean = re.sub(
        r"(\d+(?:\.\d+)?)(gb|tb|mb|kg|gr|gram|g|ml|l|pcs|pc|pack|isi|box|cm|mm)\b",
        lambda m: m.group(0) if m.group(0) in ("4g", "5g") else f"{m.group(1)} {m.group(2)}",
        _strip_accents(str(title)).lower(),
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
        if any(c.isalpha() for c in t)
        and any(c.isdigit() for c in t)
        and len(t) >= 3
        and not any(t.endswith(u) for u in UNIT_TOKENS)
    }
    return res
