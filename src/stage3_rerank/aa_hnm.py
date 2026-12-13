import numpy as np
import pandas as pd


def sample_aa_hnm(
    df_pairs: pd.DataFrame,
    lam: float = 0.5,
    neg_pos_ratio: int = 5,
    beta: float = 1.5,
    seed: int = 42,
) -> pd.DataFrame:
    """Attribute-Aware Hard Negative Mining: 40% conflict-hard, 40% semantic-hard, 20% easy."""
    pos = df_pairs[df_pairs["label"] == 1].copy()
    neg = df_pairs[df_pairs["label"] == 0].copy()

    if len(pos) == 0 or len(neg) == 0:
        out = df_pairs.copy()
        out["sample_weight"] = 1.0 + beta * ((out["label"] == 0) & (out["num_conflict"] >= 1)).astype(float)
        return out

    neg["hardness"] = 0.5 * (neg["s_img"] + neg["s_txt"]) + lam * (neg["num_conflict"] >= 1).astype(float)
    target_neg = min(len(neg), len(pos) * neg_pos_ratio)

    n_conflict = min(int(0.4 * target_neg), int((neg["num_conflict"] >= 1).sum()))
    neg_conflict = neg[neg["num_conflict"] >= 1].nlargest(n_conflict, "hardness")
    rem = neg.drop(neg_conflict.index)

    n_semantic = min(int(0.4 * target_neg), len(rem))
    neg_semantic = rem.nlargest(n_semantic, "hardness")
    rem = rem.drop(neg_semantic.index)

    n_easy = min(target_neg - len(neg_conflict) - len(neg_semantic), len(rem))
    neg_easy = rem.sample(n=n_easy, random_state=seed) if n_easy > 0 else rem.iloc[0:0]

    train_df = pd.concat([pos, neg_conflict, neg_semantic, neg_easy], ignore_index=True)
    train_df = train_df.drop(columns=["hardness"], errors="ignore")
    train_df["sample_weight"] = 1.0 + beta * (
        (train_df["label"] == 0) & (train_df["num_conflict"] >= 1)
    ).astype(float)
    return train_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
