import numpy as np
import pandas as pd

IMG_DROP_COLS = ["s_img", "phash_dist", "img_gap_u", "img_z_u", "s_prod", "s_diff"]
TXT_DROP_COLS = ["s_txt", "s_tfidf", "txt_gap_u", "txt_z_u", "s_prod", "s_diff"]


def apply_modality_dropout(
    df: pd.DataFrame,
    p_drop_img: float = 0.15,
    p_drop_txt: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Randomly mask image or text features to NaN so GBDT learns missing-modality fallback."""
    out = df.copy()
    rng = np.random.default_rng(seed)
    r = rng.random(len(out))

    mask_img = r < p_drop_img
    mask_txt = (r >= p_drop_img) & (r < p_drop_img + p_drop_txt)

    for col in IMG_DROP_COLS:
        if col in out.columns:
            out.loc[mask_img, col] = np.nan
    out.loc[mask_img, "is_img_missing"] = 1

    for col in TXT_DROP_COLS:
        if col in out.columns:
            out.loc[mask_txt, col] = np.nan
    out.loc[mask_txt, "is_txt_missing"] = 1
    return out
