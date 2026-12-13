from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def _size_bin(size: int) -> int:
    if size <= 2:
        return 0
    if size <= 5:
        return 1
    if size <= 15:
        return 2
    return 3


def make_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
    group_col: str = "label_group",
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Assign leak-free group-aware folds stratified by label_group size bin."""
    out = df.copy().reset_index(drop=True)
    group_sizes = out.groupby(group_col)[group_col].transform("count")
    strat_labels = group_sizes.map(_size_bin).to_numpy()
    groups = out[group_col].to_numpy()

    n_groups = out[group_col].nunique()
    if n_groups < n_splits:
        raise ValueError(f"Need at least {n_splits} distinct {group_col} values, got {n_groups}.")

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    out["fold"] = -1
    for fold, (_, val_idx) in enumerate(sgkf.split(out, strat_labels, groups)):
        out.loc[val_idx, "fold"] = fold

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(output_path, index=False)
    return out
