import numpy as np
import pandas as pd


def sample_aa_hnm(
    df_pairs: pd.DataFrame,
    lam: float = 0.4,
    neg_pos_ratio: int = 10,
    beta: float = 0.5,
    seed: int = 42,
) -> pd.DataFrame:
    """Vectorized Attribute-Aware Hard Negative Mining using high-precision hard conflicts."""
    conf_col = "num_hard_conflict" if "num_hard_conflict" in df_pairs.columns else "num_conflict"
    pos = df_pairs[df_pairs["label"] == 1]
    neg = df_pairs[df_pairs["label"] == 0]

    if len(pos) == 0 or len(neg) == 0:
        out = df_pairs.copy()
        out["sample_weight"] = (
            1.0 + beta * ((out["label"] == 0) & (out[conf_col] >= 1)).to_numpy(dtype=np.float32)
        )
        return out

    s_img = neg["s_img"].to_numpy(dtype=np.float32)
    s_txt = neg["s_txt"].to_numpy(dtype=np.float32)
    hc_mask = neg[conf_col].to_numpy() >= 1
    hardness = 0.5 * (s_img + s_txt) + lam * hc_mask.astype(np.float32)

    target_neg = min(len(neg), len(pos) * neg_pos_ratio)

    idx_hc = np.where(hc_mask)[0]
    n_conflict = min(int(0.25 * target_neg), len(idx_hc))
    if n_conflict > 0:
        top_c = np.argpartition(-hardness[idx_hc], n_conflict - 1)[:n_conflict]
        sel_c = idx_hc[top_c]
    else:
        sel_c = np.array([], dtype=np.int64)

    used = np.zeros(len(neg), dtype=bool)
    used[sel_c] = True

    rem_idx = np.where(~used)[0]
    n_semantic = min(int(0.45 * target_neg), len(rem_idx))
    if n_semantic > 0:
        top_s = np.argpartition(-hardness[rem_idx], n_semantic - 1)[:n_semantic]
        sel_s = rem_idx[top_s]
    else:
        sel_s = np.array([], dtype=np.int64)
    used[sel_s] = True

    rem_idx = np.where(~used)[0]
    n_easy = min(target_neg - len(sel_c) - len(sel_s), len(rem_idx))
    rng = np.random.default_rng(seed)
    sel_e = rng.choice(rem_idx, size=n_easy, replace=False) if n_easy > 0 else np.array([], dtype=np.int64)

    sel_neg = neg.iloc[np.concatenate([sel_c, sel_s, sel_e])]
    train_df = pd.concat([pos, sel_neg], ignore_index=True)
    train_df["sample_weight"] = (
        1.0 + beta * ((train_df["label"].to_numpy() == 0) & (train_df[conf_col].to_numpy() >= 1))
    ).astype(np.float32)
    return train_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
