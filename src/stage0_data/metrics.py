import numpy as np
import pandas as pd


def build_true_groups(df: pd.DataFrame, id_col: str = "posting_id", group_col: str = "label_group") -> dict[str, set]:
    group_map = df.groupby(group_col)[id_col].apply(set).to_dict()
    return {
        pid: group_map[grp]
        for pid, grp in zip(df[id_col], df[group_col])
    }


def compute_rowwise_f1(true_groups: dict[str, set], pred_groups: dict[str, set]) -> float:
    scores = []
    for pid, t_i in true_groups.items():
        p_i = pred_groups.get(pid, {pid}) | {pid}
        inter = len(t_i & p_i)
        scores.append((2.0 * inter) / (len(t_i) + len(p_i)))
    return float(np.mean(scores)) if scores else 0.0


def _groups_to_undirected_pairs(groups: dict[str, set]) -> set[tuple]:
    pairs = set()
    for u, nbrs in groups.items():
        for v in nbrs:
            if u < v:
                pairs.add((u, v))
    return pairs


def compute_pair_metrics(true_groups: dict[str, set], pred_groups: dict[str, set]) -> dict[str, float]:
    true_pairs = _groups_to_undirected_pairs(true_groups)
    pred_pairs = _groups_to_undirected_pairs(pred_groups)

    tp = len(true_pairs & pred_pairs)
    precision = tp / len(pred_pairs) if pred_pairs else (1.0 if not true_pairs else 0.0)
    recall = tp / len(true_pairs) if true_pairs else 1.0
    pair_f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "pair_f1": float(pair_f1),
        "rowwise_f1": compute_rowwise_f1(true_groups, pred_groups),
    }


def compute_recall_at_k(true_groups: dict[str, set], retrieved_neighbors: dict[str, set]) -> float:
    """Fraction of true matching pairs (u, v) recovered in candidate sets."""
    total_true = 0
    total_hit = 0
    for pid, t_i in true_groups.items():
        others = t_i - {pid}
        if not others:
            continue
        nbrs = retrieved_neighbors.get(pid, set())
        total_true += len(others)
        total_hit += len(others & nbrs)
    return float(total_hit / total_true) if total_true > 0 else 1.0
