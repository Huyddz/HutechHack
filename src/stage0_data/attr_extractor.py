import ast
import re
import unicodedata
from pathlib import Path
import pandas as pd

UNIT_CONVERSION: dict[str, dict[str, float]] = {
    "storage": {"tb": 1024.0, "gb": 1.0, "mb": 1.0 / 1024.0},
    "weight": {"kg": 1000.0, "gram": 1.0, "gr": 1.0, "g": 1.0, "mg": 0.001},
    "volume": {"liter": 1000.0, "ltr": 1000.0, "l": 1000.0, "ml": 1.0},
    "length": {"cm": 1.0, "mm": 0.1, "inch": 2.54, "inci": 2.54},
    "pack": {
        "pcs": 1.0,
        "pc": 1.0,
        "pack": 1.0,
        "pak": 1.0,
        "isi": 1.0,
        "box": 1.0,
        "sachet": 1.0,
        "biji": 1.0,
        "buah": 1.0,
    },
}

TIERS = {"pro", "max", "plus", "ultra", "mini", "lite", "air", "se", "5g", "4g"}

NOISE_CODES = {
    "2in1", "3in1", "4in1", "5in1", "6in1", "7in1", "8in1", "10in1",
    "3d", "4d", "5d", "9d", "10d", "24h", "48h", "72h", "24jam", "100%",
    "a4", "a5", "a3", "b5", "f4", "uv400", "spf50", "spf30", "usb3", "usb2", "typec",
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

_ALL_UNITS = sorted(
    {u for m in UNIT_CONVERSION.values() for u in m} | {"m", "x"},
    key=len,
    reverse=True,
)
_UNIT_TOKEN_RE = re.compile(rf"^\d+(?:\.\d+)?(?:{'|'.join(_ALL_UNITS)})$")
_SPLIT_UNIT_RE = re.compile(
    r"(?<![a-z0-9])(\d+(?:\.\d+)?)(tb|gb|mb|kg|gram|gr|g|mg|liter|ltr|ml|l|pcs|pc|pack|pak|isi|box|sachet|biji|buah|cm|mm|inch|inci)\b"
)
_ATTR_PATTERNS = {
    name: re.compile(
        rf"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*({'|'.join(sorted(umap, key=len, reverse=True))})\b"
    )
    for name, umap in UNIT_CONVERSION.items()
}
_ISI_PREFIX_RE = re.compile(r"\b(?:isi|pack\s+of|set\s+of)\s*(\d+)\b")
_STANDALONE_NUM_RE = re.compile(r"(?<![a-z0-9])(\d+(?:\.\d+)?)(?![a-z0-9])")
_CODE_SPLIT_RE = re.compile(r"^([a-z]+)[-]?(\d+[a-z0-9]*)$")


def _strip_accents(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text)
    stripped = "".join(c for c in nfd if unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFC", stripped).replace("đ", "d").replace("Đ", "D")


def clean_bytes_literal(text: str) -> str:
    """Safely decode Python bytes-literal wrappers such as b'...' found in Shopee titles."""
    s = str(text).strip()
    if len(s) >= 3 and s[0] == "b" and s[1] in ("'", '"') and s[-1] == s[1]:
        try:
            val = ast.literal_eval(s)
            if isinstance(val, (bytes, bytearray)):
                return val.decode("utf-8", errors="ignore")
        except Exception:
            pass
    return s


def normalize_search_text(text: str) -> str:
    """Decode byte literals and normalize common e-commerce spacing/typo variants."""
    s = clean_bytes_literal(text)
    for pat, repl in _SEARCH_TYPO_FIXES:
        s = pat.sub(repl, s)
    return re.sub(r"\s+", " ", s).strip()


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


def normalize_title(text: str) -> str:
    text = _strip_accents(normalize_search_text(text)).lower().strip()

    # Keep standalone 4g/5g intact as network tier instead of splitting as grams
    def _split_match(m: re.Match) -> str:
        if m.group(0) in ("4g", "5g"):
            return m.group(0)
        return f"{m.group(1)} {m.group(2)}"

    return _SPLIT_UNIT_RE.sub(_split_match, text)


def extract_attributes(title: str) -> dict:
    clean = normalize_title(title)
    attrs: dict = {
        "storage": None,
        "weight": None,
        "volume": None,
        "length": None,
        "pack": None,
        "storage_vals": set(),
        "weight_vals": set(),
        "volume_vals": set(),
        "length_vals": set(),
        "pack_vals": set(),
        "storage_all": [],
        "weight_all": [],
        "volume_all": [],
        "length_all": [],
        "pack_all": [],
        "tiers": set(),
        "model_codes": set(),
        "numbers": set(),
        "tokens": set(),
        "first_tokens": (),
        "title_len": 0,
        "product_type": extract_product_type(title),
    }

    for attr_name, pattern in _ATTR_PATTERNS.items():
        vals: set[float] = set()
        first_val = None
        for m in pattern.finditer(clean):
            raw_tok = m.group(0).replace(" ", "")
            if attr_name == "weight" and raw_tok in ("4g", "5g"):
                continue
            val = float(m.group(1))
            if val <= 0:
                continue
            conv = round(val * UNIT_CONVERSION[attr_name][m.group(2)], 4)
            if attr_name == "pack" and conv > 1000:
                continue
            vals.add(conv)
            if first_val is None:
                first_val = conv
        if attr_name == "pack":
            for m in _ISI_PREFIX_RE.finditer(clean):
                v = float(m.group(1))
                if 1 <= v <= 1000:
                    vals.add(v)
                    if first_val is None:
                        first_val = v
        sorted_vals = sorted(vals)
        attrs[f"{attr_name}_vals"] = vals
        attrs[f"{attr_name}_all"] = sorted_vals
        attrs[attr_name] = first_val

    toks = re.findall(r"[a-z0-9\-]+", clean)
    attrs["tokens"] = {t for t in toks if len(t) >= 2}
    attrs["first_tokens"] = tuple(t for t in toks[:3] if len(t) >= 2)
    attrs["title_len"] = len(toks)
    attrs["numbers"] = {
        m.group(1).lstrip("0") or "0"
        for m in _STANDALONE_NUM_RE.finditer(clean)
        if len(m.group(1)) <= 6
    }

    for tok in toks:
        if tok in TIERS:
            attrs["tiers"].add(tok)
        clean_tok = tok.replace("-", "")
        if clean_tok in NOISE_CODES or tok in TIERS or _UNIT_TOKEN_RE.match(clean_tok):
            continue
        has_alpha = any(c.isalpha() for c in clean_tok)
        has_digit = any(c.isdigit() for c in clean_tok)
        if has_alpha and has_digit and len(clean_tok) >= 3:
            attrs["model_codes"].add(clean_tok)

    return attrs


def has_near_miss_code(cu: set[str], cv: set[str]) -> int:
    """Detect high-precision variant code conflicts sharing an alpha prefix (e.g. g304 vs g305)."""
    if not cu or not cv or (cu & cv):
        return 0
    prefix_map: dict[str, set[str]] = {}
    for code in cu:
        m = _CODE_SPLIT_RE.match(code)
        if m and (len(m.group(1)) >= 2 or len(m.group(2)) >= 2):
            prefix_map.setdefault(m.group(1), set()).add(m.group(2))
    if not prefix_map:
        return 0
    for code in cv:
        m = _CODE_SPLIT_RE.match(code)
        if m and (len(m.group(1)) >= 2 or len(m.group(2)) >= 2):
            if m.group(1) in prefix_map and m.group(2) not in prefix_map[m.group(1)]:
                return 1
    return 0


def extract_attributes_df(
    df: pd.DataFrame,
    title_col: str = "title",
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Extract normalized attributes for every row; store sets as sorted lists for Parquet."""
    records = []
    for title in df[title_col].fillna(""):
        a = extract_attributes(title)
        for k in ("storage_vals", "weight_vals", "volume_vals", "length_vals", "pack_vals"):
            a[k] = sorted(a[k])
        a["tiers"] = sorted(a["tiers"])
        a["model_codes"] = sorted(a["model_codes"])
        a["numbers"] = sorted(a["numbers"])
        a["tokens"] = sorted(a["tokens"])
        a["first_tokens"] = list(a["first_tokens"])
        records.append(a)

    attr_df = pd.DataFrame(records, index=df.index)
    if "posting_id" in df.columns:
        attr_df.insert(0, "posting_id", df["posting_id"].values)

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        attr_df.to_parquet(output_path, index=False)
    return attr_df
