import numpy as np
import pandas as pd

_IMG_TOKENS = ("img", "mm", "phash", "s_prod", "s_diff", "s_min", "s_max", "s_harm")
_TXT_TOKENS = (
    "txt", "mm", "tfidf", "tf", "tok_", "first_tok", "len_", "num_tok",
    "phi_", "type_conflict", "tier_", "code_", "near_miss",
    "num_match", "num_hard_conflict", "num_conflict",
    "s_prod", "s_diff", "s_min", "s_max", "s_harm",
)


def get_modality_cols(columns) -> tuple[list[str], list[str]]:
    """Dynamically identify all image-dependent and text-dependent feature columns."""
    exclude = {"u", "v", "label", "sample_weight", "is_img_missing", "is_txt_missing"}
    img_cols = [c for c in columns if c not in exclude and any(k in c for k in _IMG_TOKENS)]
    txt_cols = [c for c in columns if c not in exclude and any(k in c for k in _TXT_TOKENS)]
    return img_cols, txt_cols


def apply_modality_dropout(
    df: pd.DataFrame,
    p_drop_img: float = 0.12,
    p_drop_txt: float = 0.12,
    seed: int = 42,
    mode: str = "augment",
) -> pd.DataFrame:
    """
    Mask image or text features to NaN so GBDT learns missing-modality fallback.
    - mode='augment' (recommended): preserves 100% of clean rows and appends dropped copies.
    - mode='inplace': masks rows in-place (legacy behavior).
    """
    img_cols, txt_cols = get_modality_cols(df.columns)
    rng = np.random.default_rng(seed)

    if mode == "inplace":
        out = df.copy()
        r = rng.random(len(out))
        mask_img = r < p_drop_img
        mask_txt = (r >= p_drop_img) & (r < p_drop_img + p_drop_txt)
        if img_cols:
            out.loc[mask_img, img_cols] = np.nan
        out.loc[mask_img, "is_img_missing"] = 1
        if txt_cols:
            out.loc[mask_txt, txt_cols] = np.nan
        out.loc[mask_txt, "is_txt_missing"] = 1
        return out

    n = len(df)
    parts = [df]
    n_img = int(round(n * p_drop_img))
    n_txt = int(round(n * p_drop_txt))
    if n_img > 0:
        d_img = df.iloc[rng.choice(n, size=min(n_img, n), replace=False)].copy()
        if img_cols:
            d_img[img_cols] = np.nan
        d_img["is_img_missing"] = 1.0
        parts.append(d_img)
    if n_txt > 0:
        d_txt = df.iloc[rng.choice(n, size=min(n_txt, n), replace=False)].copy()
        if txt_cols:
            d_txt[txt_cols] = np.nan
        d_txt["is_txt_missing"] = 1.0
        parts.append(d_txt)
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
