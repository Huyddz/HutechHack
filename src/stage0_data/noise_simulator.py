import numpy as np
import pandas as pd


def corrupt_title(title: str, rng: np.random.Generator) -> str:
    tokens = str(title).split()
    if len(tokens) <= 1:
        return ""
    mode = rng.integers(0, 3)
    if mode == 0:
        return ""  # full missing title
    if mode == 1:
        keep = max(1, len(tokens) // 2)
        return " ".join(tokens[:keep])  # truncated title
    kept = [t for t in tokens if rng.random() > 0.5]
    return " ".join(kept) if kept else tokens[0]


def simulate_noise(
    df: pd.DataFrame,
    img_drop_rate: float = 0.15,
    txt_corrupt_rate: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Simulate missing images and missing/corrupted titles for robustness evaluation."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    n = len(out)

    img_drop = rng.random(n) < img_drop_rate
    txt_corrupt = rng.random(n) < txt_corrupt_rate

    out["is_img_dropped"] = img_drop.astype(np.int8)
    out["is_txt_corrupted"] = txt_corrupt.astype(np.int8)

    if "title" in out.columns:
        titles = out["title"].astype(str).tolist()
        out["title"] = [
            corrupt_title(t, rng) if drop else t
            for t, drop in zip(titles, txt_corrupt)
        ]
    return out
