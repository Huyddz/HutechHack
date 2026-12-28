import re
import unicodedata
from pathlib import Path
import pandas as pd

UNIT_CONVERSION: dict[str, dict[str, float]] = {
    "storage": {"tb": 1024.0, "gb": 1.0, "mb": 1.0 / 1024.0},
    "weight": {"kg": 1000.0, "gram": 1.0, "gr": 1.0, "g": 1.0, "mg": 0.001},
    "volume": {"liter": 1000.0, "l": 1000.0, "ml": 1.0},
    "length": {"m": 100.0, "cm": 1.0, "mm": 0.1},
    "pack": {"pcs": 1.0, "pc": 1.0, "pack": 1.0, "isi": 1.0, "box": 1.0, "x": 1.0},
}

TIERS = {"pro", "max", "plus", "ultra", "mini", "lite", "air", "se", "5g", "4g"}

_ALL_UNITS = sorted(
    {u for m in UNIT_CONVERSION.values() for u in m},
    key=len,
    reverse=True,
)
_UNIT_TOKEN_RE = re.compile(rf"^\d+(?:\.\d+)?(?:{'|'.join(_ALL_UNITS)})$")
_SPLIT_UNIT_RE = re.compile(
    r"(\d+(?:\.\d+)?)(tb|gb|mb|kg|gram|gr|g|mg|liter|ml|l|pcs|pc|pack|isi|box|cm|mm|m)\b"
)
_ATTR_PATTERNS = {
    name: re.compile(
        rf"(\d+(?:\.\d+)?)\s*({'|'.join(sorted(umap, key=len, reverse=True))})\b"
    )
    for name, umap in UNIT_CONVERSION.items()
}


def _strip_accents(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text)
    stripped = "".join(c for c in nfd if unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFC", stripped).replace("đ", "d").replace("Đ", "D")


def normalize_title(text: str) -> str:
    text = _strip_accents(str(text)).lower().strip()
    # shortcut: keep standalone 4g/5g intact as network tier instead of splitting as grams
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
        "tiers": set(),
        "model_codes": set(),
    }

    for attr_name, pattern in _ATTR_PATTERNS.items():
        vals = sorted({
            round(float(m.group(1)) * UNIT_CONVERSION[attr_name][m.group(2)], 4)
            for m in pattern.finditer(clean)
            if m.group(0) not in ("4g", "5g")
        })
        if vals:
            attrs[attr_name] = vals[0]
            attrs[f"{attr_name}_all"] = vals
        else:
            attrs[f"{attr_name}_all"] = []

    for tok in re.findall(r"[a-z0-9\-]+", clean):
        if tok in TIERS:
            attrs["tiers"].add(tok)
        has_alpha = any(c.isalpha() for c in tok)
        has_digit = any(c.isdigit() for c in tok)
        if has_alpha and has_digit and len(tok) >= 3 and tok not in TIERS and not _UNIT_TOKEN_RE.match(tok):
            attrs["model_codes"].add(tok.replace("-", ""))

    attrs["product_type"] = None
    try:
        from models_def import extract_product_type
        attrs["product_type"] = extract_product_type(title)
    except Exception:
        pass
    return attrs


def extract_attributes_df(
    df: pd.DataFrame,
    title_col: str = "title",
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Extract normalized attributes for every row; store sets as sorted lists for Parquet."""
    records = []
    for title in df[title_col].fillna(""):
        a = extract_attributes(title)
        a["tiers"] = sorted(a["tiers"])
        a["model_codes"] = sorted(a["model_codes"])
        records.append(a)

    attr_df = pd.DataFrame(records, index=df.index)
    if "posting_id" in df.columns:
        attr_df.insert(0, "posting_id", df["posting_id"].values)

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        attr_df.to_parquet(output_path, index=False)
    return attr_df
