import ast
import re
import unicodedata
from pathlib import Path
import pandas as pd

PARSER_SCHEMA_VERSION = "2.0"

UNIT_CONVERSION: dict[str, dict[str, float]] = {
    "storage": {"tb": 1024.0, "gb": 1.0, "mb": 1.0 / 1024.0},
    "weight": {"kg": 1000.0, "gram": 1.0, "gr": 1.0, "g": 1.0, "mg": 0.001},
    "volume": {"liter": 1000.0, "litre": 1000.0, "ltr": 1000.0, "lit": 1000.0, "l": 1000.0, "ml": 1.0},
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

# Split variants from network generations so "4G" vs unspecified = UNKNOWN (0), never conflict.
VARIANT_TIERS = {"pro_max", "pro", "max", "plus", "ultra", "mini", "lite", "air", "se", "fe"}
NETWORK_TIERS = {"4g", "5g"}
TIERS = VARIANT_TIERS | NETWORK_TIERS

NOISE_CODES = {
    "2in1", "3in1", "4in1", "5in1", "6in1", "7in1", "8in1", "10in1",
    "3d", "4d", "5d", "9d", "10d", "24h", "48h", "72h", "24jam", "100%",
    "a4", "a5", "a3", "b5", "f4", "uv400", "spf50", "spf30", "usb3", "usb2", "typec",
}

_SEARCH_TYPO_FIXES = (
    # Narrow multilingual aliases (Vietnamese <-> English)
    (re.compile(r"\b(?:đồng\s+hồ\s+thông\s+minh|dong\s+ho\s+thong\s+minh)\b", re.I), "smartwatch"),
    (re.compile(r"\b(?:sạc\s+dự\s+phòng|sac\s+du\s+phong)\b", re.I), "powerbank"),
    (re.compile(r"\b(?:ốp\s+lưng|op\s+lung)\b", re.I), "phone case"),
    (re.compile(r"\b(?:dây\s+đeo\s+đồng\s+hồ|day\s+deo\s+dong\s+ho)\b", re.I), "watch strap"),
    (re.compile(r"\b(?:kính\s+cường\s+lực|kinh\s+cuong\s+luc|miếng\s+dán\s+màn\s+hình|mieng\s+dan\s+man\s+hinh)\b", re.I), "screen protector"),
    (re.compile(r"\b(?:tai\s+nghe\s+không\s+dây|tai\s+nghe\s+khong\s+day)\b", re.I), "earbuds"),
    # Compound & common typo normalization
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

# Order matters: accessories/protectors come BEFORE host devices so "iphone 8 plus case" != "phone".
PRODUCT_TYPE_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    ("lens_protector", re.compile(r"\b(?:lens\s+protector|camera\s+lens\s+(?:protector|film|glass|guard|cover)|camera\s+film|pelindung\s+(?:kamera|lensa)|dan\s+camera|kinh\s+bao\s+ve\s+camera|ring\s+camera)\b", re.I)),
    ("watch_strap", re.compile(r"\b(?:watch\s*strap|strap\s+pengganti|tali\s+jam|day\s+deo\s+dong\s+ho|watch\s+band)\b", re.I)),
    ("screen_protector", re.compile(r"\b(?:screen\s+guard|screen\s+protector|tempered\s+glass|anti\s+gores|kinh\s+cuong\s+luc|mieng\s+dan\s+man\s+hinh|hydrogel)\b", re.I)),
    ("accessory_case", re.compile(r"\b(?:phone\s+case|case|casing|cover|flip\s+cover|softcase|hardcase|op\s+lung|bao\s+da|silicone\s+sleeve|bumper)\b", re.I)),
    ("accessory_holder", re.compile(r"\b(?:holder|bracket|mount|stand|tripod|gimbal|selfie\s+stick|tongsis|gia\s+do)\b", re.I)),
    ("accessory_cable", re.compile(r"\b(?:charging\s+cable|data\s+cable|usb\s+cable|cable|kabel|cap\s+sac|cord|usb\s+hub|dongle)\b", re.I)),
    ("accessory_charger", re.compile(r"\b(?:charger|charging\s+(?:brick|block|adapter|dock)|power\s+adapter|adapter|adaptor|cu\s+sac|coc\s+sac)\b", re.I)),
    ("powerbank", re.compile(r"\b(?:powerbank|sac\s+du\s+phong)\b", re.I)),
    ("watch", re.compile(r"\b(?:smartwatch|smartband|jam\s+tangan|wristwatch|dong\s+ho|fitness\s+tracker|mi\s+band|watch)\b", re.I)),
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
    ("furniture", re.compile(r"\b(?:coffee\s+tables?|dining\s+tables?|side\s+tables?|office\s+chairs?|sofas?|bookshel(?:f|ves)|wardrobes?|cabinets?|nightstands?|ban\s+tra|ban\s+lam\s+viec|ghe)\b", re.I)),
    ("tools", re.compile(r"\b(?:screwdriver|obeng|drill|wrench|pliers|hammer|kunci|tua\s+vit|may\s+khoan|opening\s+tools)\b", re.I)),
    ("light", re.compile(r"\b(?:lamp|bulb|flashlight|lantern|den\s+led|den\s+pin|lampu)\b", re.I)),
    ("bag", re.compile(r"\b(?:backpack|handbag|duffel|tote\s+bag|sling\s+bag|tas|ransel|dompet|wallet|balo|tui\s+xach|vi\s+da)\b", re.I)),
    ("shoes", re.compile(r"\b(?:running\s+shoes|sneakers|sandals|boots|slippers|sepatu|sandal|giay|dep|shoes)\b", re.I)),
    ("apparel", re.compile(r"\b(?:t-shirt|shirt|dress|jacket|hoodie|jeans|gamis|kemeja|kaos|celana|baju|hijab|ao\s+thun|quan|vay)\b", re.I)),
    ("beauty", re.compile(r"\b(?:serum|sunscreen|moisturizer|moisturiser|lotion|shampoo|lipstick|powder|cleanser|perfume|parfum|kem\s+duong|son\s+moi|dau\s+goi|sua\s+rua\s+mat)\b", re.I)),
    ("baby", re.compile(r"\b(?:diaper|stroller|baby\s+towel|baby\s+blanket|popok|selimut\s+bayi|bim|xe\s+day\s+be|khan\s+tam\s+be|wipes)\b", re.I)),
    ("bottle", re.compile(r"\b(?:tumbler|thermos|water\s+bottle|flask|botol\s+minum|binh\s+giu\s+nhiet|binh\s+nuoc)\b", re.I)),
    ("supplement", re.compile(r"\b(?:whey|protein|vitamin|supplement|capsule|gummy|omega|collagen)\b", re.I)),
    ("food", re.compile(r"\b(?:coffee|kopi|chocolate|coklat|cokelat|tea|teh|snack|biskuit|biscuit|noodle|mie|luncheon|honey|madu|sauce|sambal|ca\s+phe|tra|banh)\b", re.I)),
    ("pet", re.compile(r"\b(?:dog\s+food|cat\s+food|pet\s+food|litter|collar|leash|kucing|anjing)\b", re.I)),
    ("toy", re.compile(r"\b(?:lego|puzzle|doll|action\s+figure|mainan|boneka|do\s+choi)\b", re.I)),
    ("stationery", re.compile(r"\b(?:notebook|pen|pencil|marker|binder|sticker|buku\s+tulis|pulpen|but)\b", re.I)),
)

BRAND_ALIASES: dict[str, tuple[str, ...]] = {
    "nike": ("nike",),
    "adidas": ("adidas",),
    "puma": ("puma",),
    "klepe": ("klepe",),
    "apple": ("apple", "iphone", "ipad", "macbook", "airpods"),
    "samsung": ("samsung", "galaxy"),
    "xiaomi": ("xiaomi", "redmi", "poco"),
    "oppo": ("oppo",),
    "vivo": ("vivo",),
    "realme": ("realme",),
    "huawei": ("huawei", "honor"),
    "oneplus": ("oneplus",),
    "google": ("google", "pixel"),
    "sony": ("sony",),
    "anker": ("anker",),
    "logitech": ("logitech",),
    "jbl": ("jbl",),
    "bose": ("bose",),
    "lg": ("lg",),
    "dell": ("dell",),
    "hp": ("hp",),
    "lenovo": ("lenovo",),
    "asus": ("asus",),
    "acer": ("acer",),
    "canon": ("canon",),
    "nikon": ("nikon",),
    "panasonic": ("panasonic",),
    "philips": ("philips",),
    "kitchenaid": ("kitchenaid",),
    "amazonbasics": ("amazonbasics", "amazon basics"),
    "pampers": ("pampers",),
    "huggies": ("huggies",),
    "johnsons": ("johnson's", "johnsons"),
    "nivea": ("nivea",),
    "loreal": ("l'oreal", "loreal"),
    "maybelline": ("maybelline",),
    "kopiko": ("kopiko",),
    "indomie": ("indomie",),
    "nescafe": ("nescafe",),
    "garmin": ("garmin",),
    "fitbit": ("fitbit",),
    "casio": ("casio",),
    "seiko": ("seiko",),
}
_BRAND_PATTERNS: list[tuple[str, re.Pattern]] = [
    (canon, re.compile(rf"\b(?:{'|'.join(re.escape(a) for a in aliases)})\b", re.I))
    for canon, aliases in BRAND_ALIASES.items()
]
_ACCESSORY_TYPES = {"lens_protector", "watch_strap", "screen_protector", "accessory_case", "accessory_holder", "accessory_cable", "accessory_charger"}
_COMPAT_SPLIT_RE = re.compile(r"\b(?:for|compatible\s+with|fits|untuk|buat|danh\s+cho|cho)\b", re.I)

_ALL_UNITS = sorted(
    {u for m in UNIT_CONVERSION.values() for u in m} | {"m", "x", "mah", "ah", "ct", "count", "wipes", "wipe"},
    key=len,
    reverse=True,
)
_UNIT_TOKEN_RE = re.compile(rf"^\d+(?:\.\d+)?(?:{'|'.join(_ALL_UNITS)})$")
_SPLIT_UNIT_RE = re.compile(
    r"(?<![a-z0-9])(\d+(?:,\d{3})*(?:\.\d+)?)(tb|gb|mb|kg|gram|gr|g|mg|liter|litre|ltr|lit|ml|l|pcs|pc|pack|pak|isi|box|sachet|biji|buah|cm|mm|inch|inci|mah|ah|ct)\b"
)
_ATTR_PATTERNS = {
    name: re.compile(
        rf"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*({'|'.join(sorted(umap, key=len, reverse=True))})\b"
    )
    for name, umap in UNIT_CONVERSION.items()
}
_ISI_PREFIX_RE = re.compile(r"\b(?:isi|pack\s+of|set\s+of)\s*(\d+)\b")
_PACK_MULT_COUNT_RE = re.compile(r"\b(\d+)\s*[x×]\s*(\d+)\s*(?:ct|count|wipes?|pcs?|pack|sheet|sheets)\b")
_PACK_MULT_WEIGHT_RE = re.compile(r"\b(\d+)\s*[x×]\s*(\d+(?:\.\d+)?)\s*(kg|gram|gr|g|mg)\b")
_PACK_MULT_VOL_RE = re.compile(r"\b(\d+)\s*[x×]\s*(\d+(?:\.\d+)?)\s*(liter|litre|ltr|lit|l|ml)\b")
_PACK_COUNT_RE = re.compile(r"(?:\b(?:pack\s+of|set\s+of|case\s+of)\s*(\d+)\b|\b(\d+)\s*[- ]?pack\b)")
_UNITS_PER_PACK_RE = re.compile(r"(?:\b(\d+)\s*(?:ct|count|wipes?|sheets?)\b|\bisi\s*(\d+)\b)")
_BATTERY_RE = re.compile(r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*(mah|ah)\b")
_RAM_RE = re.compile(r"(?:\bram\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*(gb|mb)\b|\b(\d+(?:\.\d+)?)\s*(gb|mb)\s*ram\b)")
_ROM_RE = re.compile(r"(?:\b(?:rom|ssd|storage)\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*(tb|gb|mb)\b|\b(\d+(?:\.\d+)?)\s*(tb|gb|mb)\s*(?:rom|ssd|storage)\b)")
_SLASH_RAM_ROM_RE = re.compile(r"\b(\d+)\s*gb\s*/\s*(\d+)\s*(gb|tb)\b")
_GALAXY_MODEL_RE = re.compile(r"\bgalaxy\s+(s|a|j|m|z|note)\s*(\d{1,2}(?:e|\+|plus|ultra|fe)?)\b")
_IPHONE_MODEL_RE = re.compile(r"\biphone\s*(xr|xs|x|\d{1,2})\b")
_STANDALONE_NUM_RE = re.compile(r"(?<![a-z0-9])(\d+(?:\.\d+)?)(?![a-z0-9])")
_CODE_SPLIT_RE = re.compile(r"^([a-z]+)[-]?(\d+[a-z0-9]*)$")
_UNWRAPPED_HEX_ESC_RE = re.compile(r"(?:\\x[0-9a-fA-F]{2})+")
_UNWRAPPED_UNI_ESC_RE = re.compile(r"\\u[0-9a-fA-F]{4}")


def _strip_accents(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text)
    stripped = "".join(c for c in nfd if unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFC", stripped).replace("đ", "d").replace("Đ", "D")


def _decode_hex_match(m: re.Match) -> str:
    raw = m.group(0)
    try:
        bs = bytes(int(h, 16) for h in raw.split("\\x")[1:])
        return bs.decode("utf-8")
    except Exception:
        return raw


def clean_bytes_literal(text: str) -> str:
    """Decode Python b'...' wrappers and valid unwrapped \\xNN/\\uNNNN UTF-8 escapes."""
    if not isinstance(text, str):
        return ""
    s = text.strip()
    if len(s) >= 3 and s[0] == "b" and s[1] in ("'", '"') and s[-1] == s[1]:
        try:
            val = ast.literal_eval(s)
            if isinstance(val, (bytes, bytearray)):
                return val.decode("utf-8", errors="ignore")
        except Exception:
            pass
    if "\\x" in s:
        s = _UNWRAPPED_HEX_ESC_RE.sub(_decode_hex_match, s)
    if "\\u" in s:
        try:
            s = _UNWRAPPED_UNI_ESC_RE.sub(lambda m: chr(int(m.group(0)[2:], 16)), s)
        except Exception:
            pass
    return s


_NORM_UNIT_MASS_RE = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(kg|kilograms?|gr|grams?|g)\b", re.I)
_NORM_UNIT_VOL_RE = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(l|liters?|litres?|l[ií]t|ltr|ml)\b", re.I)
_NORM_UNIT_COMPACT_RE = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(tb|gb|mb|mah|ah)\b", re.I)


def _fmt_num(val: float) -> str:
    return str(int(val)) if abs(val - round(val)) < 1e-6 else f"{val:g}"


def normalize_units(text: str) -> str:
    """Canonicalize measurement units (e.g. '0.5 kg', '0,5kg', '500 gr' -> '500g') without altering display title."""
    if not text:
        return ""
    def _mass(m: re.Match) -> str:
        val = float(m.group(1).replace(",", "."))
        unit = m.group(2).lower()
        return f"{_fmt_num(val * 1000.0)}g" if unit.startswith("k") else f"{_fmt_num(val)}g"
    def _vol(m: re.Match) -> str:
        val = float(m.group(1).replace(",", "."))
        unit = m.group(2).lower()
        return f"{_fmt_num(val * 1000.0)}ml" if unit.startswith("l") else f"{_fmt_num(val)}ml"
    def _compact(m: re.Match) -> str:
        num = m.group(1)
        if "," in num:
            num = num.replace(",", "") if re.match(r"^\d{1,3}(?:,\d{3})+$", num) else num.replace(",", ".")
        return f"{num}{m.group(2)}"
    s = _NORM_UNIT_MASS_RE.sub(_mass, text)
    s = _NORM_UNIT_VOL_RE.sub(_vol, s)
    return _NORM_UNIT_COMPACT_RE.sub(_compact, s)


def normalize_search_text(text: str) -> str:
    """Decode byte/escape literals and normalize narrow multilingual, compound/typo, and unit variants."""
    s = clean_bytes_literal(text)
    for pat, repl in _SEARCH_TYPO_FIXES:
        s = pat.sub(repl, s)
    s = normalize_units(s)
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


def extract_brands(title: str, product_type: str | None = None, explicit_brand: str | None = None) -> set[str]:
    """Extract canonical brand set; strips compatibility clauses on accessories (e.g. 'case for Apple')."""
    out: set[str] = set()
    if isinstance(explicit_brand, str) and explicit_brand.strip():
        eb = explicit_brand.strip().lower()
        matched = False
        for canon, pat in _BRAND_PATTERNS:
            if pat.search(eb):
                out.add(canon)
                matched = True
        if not matched and len(eb) >= 2:
            out.add(eb)
        return out
    if not title or not str(title).strip():
        return out
    norm = _strip_accents(normalize_search_text(title)).lower()
    head = _COMPAT_SPLIT_RE.split(norm, maxsplit=1)[0] if (product_type in _ACCESSORY_TYPES) else norm
    for canon, pat in _BRAND_PATTERNS:
        if pat.search(head):
            out.add(canon)
    return out


def compare_product_type(type_u: str | None, type_v: str | None) -> int:
    """Tri-state head-noun comparison: +1 same, 0 missing, -1 conflict."""
    if not isinstance(type_u, str) or not isinstance(type_v, str) or not type_u or not type_v:
        return 0
    return 1 if type_u == type_v else -1


def compare_str_sets(su, sv) -> int:
    """Tri-state set comparison: +1 overlap, 0 missing on either side, -1 disjoint."""
    a = {str(x).lower() for x in (su or ()) if x is not None and str(x).strip()}
    b = {str(x).lower() for x in (sv or ()) if x is not None and str(x).strip()}
    if not a or not b:
        return 0
    return 1 if (a & b) else -1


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


def query_token_stats(query: str, candidate: str) -> tuple[int, float]:
    """Return (q_len_tokens, q_token_coverage) after compound/typo normalization."""
    qt = re.findall(r"[a-z0-9]+", _strip_accents(normalize_search_text(query)).lower())
    if not qt:
        return 0, 0.0
    ct = set(re.findall(r"[a-z0-9]+", _strip_accents(normalize_search_text(candidate)).lower()))
    q_set = set(qt)
    return len(qt), len(q_set & ct) / len(q_set)


def build_unit_query_variants(text: str) -> list[str]:
    """Generate unit-equivalent retrieval variants (e.g. '0.5kg' <-> '500g', '0.22l' <-> '220ml')."""
    base = normalize_search_text(text)
    if not base:
        return []
    low = _strip_accents(base).lower()
    variants: list[str] = []

    def _swap(m: re.Match) -> str:
        val, unit = float(m.group(1)), m.group(2)
        if unit == "kg" and val < 10:
            return f"{int(round(val * 1000))}g" if abs(val * 1000 - round(val * 1000)) < 1e-6 else f"{round(val * 1000, 1)}g"
        if unit in ("g", "gr", "gram") and val >= 100 and val % 100 == 0:
            kg = val / 1000.0
            return f"{int(kg)}kg" if kg.is_integer() else f"{kg:g}kg"
        if unit in ("l", "liter", "litre", "ltr", "lit") and val < 10:
            return f"{int(round(val * 1000))}ml"
        if unit == "ml" and val >= 100 and val % 100 == 0:
            lv = val / 1000.0
            return f"{int(lv)}l" if lv.is_integer() else f"{lv:g}l"
        return m.group(0)

    swapped = re.sub(r"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*(kg|gram|gr|g|liter|litre|ltr|lit|ml|l)\b", _swap, low)
    if swapped != low:
        variants.append(swapped)
    return variants


def normalize_title(text: str) -> str:
    text = _strip_accents(normalize_search_text(text)).lower().strip()

    # Keep standalone 4g/5g intact as network tier instead of splitting as grams
    def _split_match(m: re.Match) -> str:
        num = m.group(1).replace(",", "")
        unit = m.group(2)
        if f"{num}{unit}" in ("4g", "5g"):
            return f"{num}{unit}"
        return f"{num} {unit}"

    return _SPLIT_UNIT_RE.sub(_split_match, text)


def _to_gb(val: float, unit: str) -> float:
    return round(val * UNIT_CONVERSION["storage"][unit], 4)


def extract_attributes(title: str, explicit_brand: str | None = None) -> dict:
    clean = normalize_title(title)
    ptype = extract_product_type(title)
    attrs: dict = {
        "storage": None,
        "ram": None,
        "weight": None,
        "volume": None,
        "length": None,
        "pack": None,
        "battery_mah": None,
        "units_per_pack": None,
        "pack_count": None,
        "unit_weight_g": None,
        "unit_volume_ml": None,
        "storage_vals": set(),
        "ram_vals": set(),
        "weight_vals": set(),
        "volume_vals": set(),
        "length_vals": set(),
        "pack_vals": set(),
        "battery_mah_all": [],
        "units_per_pack_all": [],
        "pack_count_all": [],
        "unit_weight_g_all": [],
        "unit_volume_ml_all": [],
        "storage_all": [],
        "ram_all": [],
        "weight_all": [],
        "volume_all": [],
        "length_all": [],
        "pack_all": [],
        "variant_tiers": set(),
        "network_tiers": set(),
        "tiers": set(),
        "model_codes": set(),
        "brands": extract_brands(title, product_type=ptype, explicit_brand=explicit_brand),
        "numbers": set(),
        "tokens": set(),
        "first_tokens": (),
        "title_len": 0,
        "product_type": ptype,
    }

    # Battery capacity (mAh / Ah) — kept separate from model_codes
    bat_vals = set()
    for m in _BATTERY_RE.finditer(clean):
        val = float(m.group(1).replace(",", ""))
        unit = m.group(2)
        mah = round(val * (1000.0 if unit == "ah" else 1.0), 1)
        if 50 <= mah <= 200_000:
            bat_vals.add(mah)
    attrs["battery_mah_all"] = sorted(bat_vals)
    attrs["battery_mah"] = attrs["battery_mah_all"][0] if bat_vals else None

    # Pack multiplier patterns: "2 x 80ct", "12 x 500g", "6 x 220ml"
    pc_vals, up_vals, uw_vals, uv_vals = set(), set(), set(), set()
    for m in _PACK_MULT_COUNT_RE.finditer(clean):
        pc_vals.add(int(m.group(1)))
        up_vals.add(int(m.group(2)))
    for m in _PACK_MULT_WEIGHT_RE.finditer(clean):
        pc = int(m.group(1))
        uw = round(float(m.group(2)) * UNIT_CONVERSION["weight"][m.group(3)], 4)
        if 1 <= pc <= 1000 and uw > 0:
            pc_vals.add(pc)
            uw_vals.add(uw)
    for m in _PACK_MULT_VOL_RE.finditer(clean):
        pc = int(m.group(1))
        uv = round(float(m.group(2)) * UNIT_CONVERSION["volume"][m.group(3)], 4)
        if 1 <= pc <= 1000 and uv > 0:
            pc_vals.add(pc)
            uv_vals.add(uv)
    for m in _PACK_COUNT_RE.finditer(clean):
        v = int(m.group(1) or m.group(2))
        if 1 <= v <= 1000:
            pc_vals.add(v)
    for m in _UNITS_PER_PACK_RE.finditer(clean):
        v = int(m.group(1) or m.group(2))
        if 1 <= v <= 10000:
            up_vals.add(v)
    attrs["pack_count_all"] = sorted(pc_vals)
    attrs["pack_count"] = attrs["pack_count_all"][0] if pc_vals else None
    attrs["units_per_pack_all"] = sorted(up_vals)
    attrs["units_per_pack"] = attrs["units_per_pack_all"][0] if up_vals else None
    attrs["unit_weight_g_all"] = sorted(uw_vals)
    attrs["unit_weight_g"] = attrs["unit_weight_g_all"][0] if uw_vals else None
    attrs["unit_volume_ml_all"] = sorted(uv_vals)
    attrs["unit_volume_ml"] = attrs["unit_volume_ml_all"][0] if uv_vals else None

    # RAM vs ROM/Storage separation
    ram_vals, rom_vals = set(), set()
    for m in _RAM_RE.finditer(clean):
        v = float(m.group(1) or m.group(3))
        u = m.group(2) or m.group(4)
        ram_vals.add(_to_gb(v, u))
    for m in _ROM_RE.finditer(clean):
        v = float(m.group(1) or m.group(3))
        u = m.group(2) or m.group(4)
        rom_vals.add(_to_gb(v, u))
    for m in _SLASH_RAM_ROM_RE.finditer(clean):
        ram_vals.add(float(m.group(1)))
        rom_vals.add(_to_gb(float(m.group(2)), m.group(3)))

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
            if attr_name == "storage" and conv in ram_vals and rom_vals:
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
        if attr_name == "storage" and rom_vals:
            vals = rom_vals
            first_val = sorted(rom_vals)[0]
        sorted_vals = sorted(vals)
        attrs[f"{attr_name}_vals"] = vals
        attrs[f"{attr_name}_all"] = sorted_vals
        attrs[attr_name] = first_val

    # If a multiplier like "12 x 500g" was found, keep per-unit weight on unit_weight_g
    if uw_vals and not attrs["weight_all"]:
        attrs["weight_all"] = sorted(uw_vals)
        attrs["weight_vals"] = set(uw_vals)
        attrs["weight"] = attrs["weight_all"][0]
    if uv_vals and not attrs["volume_all"]:
        attrs["volume_all"] = sorted(uv_vals)
        attrs["volume_vals"] = set(uv_vals)
        attrs["volume"] = attrs["volume_all"][0]
    attrs["ram_vals"] = ram_vals
    attrs["ram_all"] = sorted(ram_vals)
    attrs["ram"] = attrs["ram_all"][0] if ram_vals else None

    # Variant tiers ("pro max" -> pro_max, distinct from plain "pro") vs network tiers (4g/5g)
    toks = re.findall(r"[a-z0-9\-]+", clean)
    attrs["tokens"] = {t for t in toks if len(t) >= 2}
    attrs["first_tokens"] = tuple(t for t in toks[:3] if len(t) >= 2)
    attrs["title_len"] = len(toks)
    attrs["numbers"] = {
        m.group(1).lstrip("0") or "0"
        for m in _STANDALONE_NUM_RE.finditer(clean)
        if len(m.group(1)) <= 6
    }

    if re.search(r"\bpro\s+max\b", clean):
        attrs["variant_tiers"].add("pro_max")
    clean_no_pm = re.sub(r"\bpro\s+max\b", "", clean)
    for tok in re.findall(r"[a-z0-9\-]+", clean_no_pm):
        if tok in VARIANT_TIERS:
            attrs["variant_tiers"].add(tok)
        elif tok in NETWORK_TIERS:
            attrs["network_tiers"].add(tok)
    attrs["tiers"] = attrs["variant_tiers"] | attrs["network_tiers"]

    # Contextual short phone model codes (allows 2-char codes like s7, j1, a8)
    for m in _GALAXY_MODEL_RE.finditer(clean):
        suffix = m.group(2).replace("plus", "+")
        attrs["model_codes"].add(f"galaxy{m.group(1)}{suffix}")
    for m in _IPHONE_MODEL_RE.finditer(clean):
        attrs["model_codes"].add(f"iphone{m.group(1)}")

    for tok in toks:
        clean_tok = tok.replace("-", "")
        if (
            clean_tok in NOISE_CODES
            or tok in TIERS
            or _UNIT_TOKEN_RE.match(clean_tok)
            or clean_tok.endswith(("mah", "ah", "ct"))
        ):
            continue
        has_alpha = any(c.isalpha() for c in clean_tok)
        has_digit = any(c.isdigit() for c in clean_tok)
        if has_alpha and has_digit and len(clean_tok) >= 3:
            attrs["model_codes"].add(clean_tok)

    return attrs


def has_near_miss_code(cu: set[str], cv: set[str]) -> int:
    """Detect high-precision variant code conflicts sharing an alpha prefix (e.g. g304 vs g305, galaxys10 vs galaxys7)."""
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


def is_identity_sufficient(q_attrs: dict, has_img: bool = False, has_txt: bool = True) -> bool:
    """Determine if a query carries enough identity signal for Auto-Match (vs Needs Review)."""
    if has_img and not has_txt:
        return True
    if has_img and has_txt:
        return True
    if not q_attrs:
        return False
    has_brand = bool(q_attrs.get("brands"))
    has_model = bool(q_attrs.get("model_codes"))
    has_spec = any(
        q_attrs.get(k)
        for k in ("storage_all", "ram_all", "battery_mah_all", "units_per_pack_all")
    )
    if has_model:
        return True
    if has_brand and (has_spec or q_attrs.get("title_len", 0) >= 3):
        return True
    return q_attrs.get("title_len", 0) >= 5 and bool(q_attrs.get("product_type"))


def evaluate_pair_decision(
    au: dict,
    av: dict,
    prob: float,
    tau_high: float,
    tau_low: float | None = None,
    must_not_link: bool = False,
    identity_ok: bool = True,
) -> dict:
    """Shared canonical decision guard for BOTH web (engine.py) and batch (predict.py)."""
    tl = min(0.40, float(tau_high)) if tau_low is None else float(tau_low)
    th = float(tau_high)

    phi_type = compare_product_type(au.get("product_type"), av.get("product_type"))
    phi_brand = compare_str_sets(au.get("brands"), av.get("brands"))
    phi_storage = compare_num_sets(au.get("storage_all"), av.get("storage_all"))
    phi_ram = compare_num_sets(au.get("ram_all"), av.get("ram_all"))
    phi_weight = compare_num_sets(au.get("weight_all"), av.get("weight_all"))
    phi_volume = compare_num_sets(au.get("volume_all"), av.get("volume_all"))
    phi_bat = compare_num_sets(au.get("battery_mah_all"), av.get("battery_mah_all"))
    phi_units = compare_num_sets(au.get("units_per_pack_all"), av.get("units_per_pack_all"), tol=0.0)
    phi_pack = compare_num_sets(au.get("pack_count_all"), av.get("pack_count_all"), tol=0.0)
    phi_uw = compare_num_sets(au.get("unit_weight_g_all"), av.get("unit_weight_g_all"))
    phi_uv = compare_num_sets(au.get("unit_volume_ml_all"), av.get("unit_volume_ml_all"))
    # Fall back to legacy pack_all only when neither side has structured pack_count/units_per_pack
    if phi_pack == 0 and phi_units == 0 and not (au.get("pack_count_all") or av.get("pack_count_all") or au.get("units_per_pack_all") or av.get("units_per_pack_all")):
        phi_pack = compare_num_sets(au.get("pack_all"), av.get("pack_all"), tol=0.0)

    cu, cv = set(au.get("model_codes") or ()), set(av.get("model_codes") or ())
    if not cu or not cv:
        phi_model = 0
    elif cu & cv:
        phi_model = 1
    else:
        phi_model = -1 if has_near_miss_code(cu, cv) else -1

    # Variant tier conflict:
    # - Both sides have variant_tiers -> compare sets (Pro vs Pro Max -> -1)
    # - Base vs Tiered on the SAME host device model (e.g. iPhone 15 vs iPhone 15 Pro, Galaxy S23 vs Galaxy S23 Ultra) -> -1
    # - Network generation (4G/5G) stays strictly in network_tiers so "64GB" vs "4G 64GB" remains UNKNOWN (0)
    vu, vv = set(au.get("variant_tiers") or ()), set(av.get("variant_tiers") or ())
    _HOST_DEVICE_TYPES = {"phone", "tablet", "laptop", "watch"}
    same_host_device = (
        phi_model == 1
        and (au.get("product_type") in _HOST_DEVICE_TYPES or av.get("product_type") in _HOST_DEVICE_TYPES)
        and phi_type != -1
    )
    if vu and vv:
        phi_variant = 1 if vu == vv else -1
    elif (vu or vv) and same_host_device:
        phi_variant = -1
    else:
        phi_variant = 0
    nu, nv = set(au.get("network_tiers") or ()), set(av.get("network_tiers") or ())
    phi_network = 0 if (not nu or not nv) else (1 if (nu & nv) else -1)

    reasons: list[str] = []
    if must_not_link:
        reasons.append("MUST_NOT_LINK")
    if phi_type == -1:
        reasons.append("TYPE_CONFLICT")
    if phi_brand == -1:
        reasons.append("BRAND_CONFLICT")
    if phi_model == -1:
        reasons.append("MODEL_CONFLICT")
    if phi_variant == -1:
        reasons.append("VARIANT_CONFLICT")
    if phi_network == -1:
        reasons.append("NETWORK_CONFLICT")
    if phi_storage == -1:
        reasons.append("STORAGE_CONFLICT")
    if phi_ram == -1:
        reasons.append("RAM_CONFLICT")
    if phi_bat == -1:
        reasons.append("BATTERY_CONFLICT")
    if phi_units == -1:
        reasons.append("UNITS_PER_PACK_CONFLICT")
    if phi_pack == -1:
        reasons.append("PACK_CONFLICT")
    if phi_weight == -1 or phi_uw == -1:
        reasons.append("WEIGHT_CONFLICT")
    if phi_volume == -1 or phi_uv == -1:
        reasons.append("VOLUME_CONFLICT")

    hard_conflicts = len([r for r in reasons if r != "MUST_NOT_LINK"])
    attr_status = {
        "type": phi_type,
        "brand": phi_brand,
        "model": phi_model,
        "variant": phi_variant,
        "network": phi_network,
        "storage": phi_storage,
        "ram": phi_ram,
        "battery_mah": phi_bat,
        "units_per_pack": phi_units,
        "pack_count": phi_pack,
        "weight": phi_weight if phi_uw == 0 else phi_uw,
        "volume": phi_volume if phi_uv == 0 else phi_uv,
    }
    num_match = sum(1 for v in attr_status.values() if v == 1)

    if must_not_link:
        decision = "REJECTED_FEEDBACK"
    elif prob >= th and hard_conflicts == 0:
        if identity_ok:
            decision = "MATCH"
        else:
            decision = "NEEDS_REVIEW"
            reasons.append("INSUFFICIENT_IDENTITY")
    elif hard_conflicts > 0 and prob >= tl:
        decision = "NEEDS_REVIEW_CONFLICT"
    elif hard_conflicts > 0:
        decision = "REJECTED_CONFLICT"
    elif prob >= tl:
        decision = "NEEDS_REVIEW"
        if not identity_ok:
            reasons.append("INSUFFICIENT_IDENTITY")
    else:
        decision = "REJECTED_LOW_SCORE"

    return {
        "decision": decision,
        "reason_codes": reasons,
        "decision_conflicts": hard_conflicts,
        "num_match": num_match,
        "attr_status": attr_status,
        "is_hard_conflict": must_not_link or hard_conflicts > 0,
    }


def extract_attributes_df(
    df: pd.DataFrame,
    title_col: str = "title",
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Extract normalized attributes for every row; store sets as sorted lists for Parquet."""
    records = []
    brands_col = df["brand"].tolist() if "brand" in df.columns else [None] * len(df)
    for title, eb in zip(df[title_col].fillna(""), brands_col):
        a = extract_attributes(title, explicit_brand=eb if pd.notna(eb) else None)
        for k in ("storage_vals", "ram_vals", "weight_vals", "volume_vals", "length_vals", "pack_vals"):
            a[k] = sorted(a[k])
        for k in ("variant_tiers", "network_tiers", "tiers", "model_codes", "brands", "numbers", "tokens"):
            a[k] = sorted(a[k])
        a["first_tokens"] = list(a["first_tokens"])
        records.append(a)

    attr_df = pd.DataFrame(records, index=df.index)
    if "posting_id" in df.columns:
        attr_df.insert(0, "posting_id", df["posting_id"].values)

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        attr_df.to_parquet(output_path, index=False)
    return attr_df
