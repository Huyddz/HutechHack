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

# Order matters: accessories/parts come BEFORE host devices so "strap for apple watch" != "watch".
PRODUCT_TYPE_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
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


def extract_product_type(title: str) -> str | None:
    """Return canonical mutually-exclusive head-noun product type (or None if ambiguous/absent)."""
    if not title or not str(title).strip():
        return None
    norm = _strip_accents(normalize_search_text(title)).lower()
    for ptype, pat in PRODUCT_TYPE_PATTERNS:
        if pat.search(norm):
            return ptype
    return None


def compare_product_type(type_u: str | None, type_v: str | None) -> int:
    """Tri-state head-noun comparison: +1 same, 0 missing, -1 conflict."""
    if not isinstance(type_u, str) or not isinstance(type_v, str) or not type_u or not type_v:
        return 0
    return 1 if type_u == type_v else -1


def query_token_stats(query: str, candidate: str) -> tuple[int, float]:
    """Return (q_len_tokens, q_token_coverage) after compound/typo normalization."""
    qt = re.findall(r"[a-z0-9]+", _strip_accents(normalize_search_text(query)).lower())
    if not qt:
        return 0, 0.0
    ct = set(re.findall(r"[a-z0-9]+", _strip_accents(normalize_search_text(candidate)).lower()))
    q_set = set(qt)
    return len(qt), len(q_set & ct) / len(q_set)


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
    res["product_type"] = extract_product_type(title)
    return res
