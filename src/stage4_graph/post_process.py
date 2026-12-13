from collections import defaultdict
import networkx as nx
import numpy as np

from src.stage0_data.metrics import compute_rowwise_f1


def _canon(u, v):
    return (u, v) if u < v else (v, u)


def graph_post_process(
    directed_preds: dict[tuple, float],
    conflict_pairs: set[tuple],
    all_pids: list,
    tau: float = 0.55,
    tau_soft: float | None = None,
    prune_conflicts: bool = True,
) -> dict:
    """Reciprocal averaging, threshold filtering, conflict-aware min-cut, and isolated fallback."""
    G = nx.Graph()
    G.add_nodes_from(all_pids)
    canon_conflicts = {_canon(a, b) for a, b in conflict_pairs}

    sym_probs: dict[tuple, float] = {}
    adj_candidates: dict = defaultdict(list)
    for (u, v), p_uv in directed_preds.items():
        if u == v:
            continue
        pair = _canon(u, v)
        if pair in sym_probs:
            continue
        p_vu = directed_preds.get((v, u), p_uv)
        p_sym = 0.5 * (p_uv + p_vu)
        sym_probs[pair] = p_sym
        adj_candidates[u].append((v, p_sym))
        adj_candidates[v].append((u, p_sym))
        if p_sym >= tau:
            G.add_edge(u, v, weight=p_sym)

    if prune_conflicts and canon_conflicts:
        for comp_nodes in list(nx.connected_components(G)):
            if len(comp_nodes) < 2:
                continue
            ordered = sorted(comp_nodes)
            subG = G.subgraph(ordered).copy()
            comp_conflicts = [
                (ordered[i], ordered[j])
                for i in range(len(ordered))
                for j in range(i + 1, len(ordered))
                if (ordered[i], ordered[j]) in canon_conflicts
            ]
            for a, b in comp_conflicts:
                while nx.has_path(subG, a, b):
                    path = nx.shortest_path(subG, a, b)
                    edges_on_path = [(path[i], path[i + 1]) for i in range(len(path) - 1)]
                    weakest_edge = min(edges_on_path, key=lambda e: subG[e[0]][e[1]]["weight"])
                    subG.remove_edge(*weakest_edge)
                    if G.has_edge(*weakest_edge):
                        G.remove_edge(*weakest_edge)

    if tau_soft is not None:
        isolated = [pid for pid in all_pids if G.degree(pid) == 0]
        for pid in isolated:
            cands = sorted(adj_candidates.get(pid, ()), key=lambda x: x[1], reverse=True)
            for nbr, p_sym in cands:
                if p_sym < tau_soft:
                    break
                if prune_conflicts:
                    nbr_comp = nx.node_connected_component(G, nbr)
                    if any(_canon(pid, x) in canon_conflicts for x in nbr_comp):
                        continue
                G.add_edge(pid, nbr, weight=p_sym)
                break

    pred_groups = {}
    for comp_nodes in nx.connected_components(G):
        comp_set = set(comp_nodes)
        for pid in comp_set:
            pred_groups[pid] = comp_set
    return pred_groups


def tune_threshold(
    val_directed_preds: dict[tuple, float],
    val_conflicts: set[tuple],
    val_true_groups: dict,
    all_val_pids: list,
    tau_min: float = 0.30,
    tau_max: float = 0.85,
    tau_steps: int = 23,
    tau_soft: float | None = None,
    prune_conflicts: bool = True,
) -> tuple[float, float]:
    """Grid-search threshold tau on Validation Row-wise F1."""
    best_tau, best_f1 = 0.5, -1.0
    for tau in np.linspace(tau_min, tau_max, tau_steps):
        pred_groups = graph_post_process(
            val_directed_preds,
            val_conflicts,
            all_val_pids,
            tau=float(tau),
            tau_soft=tau_soft,
            prune_conflicts=prune_conflicts,
        )
        f1 = compute_rowwise_f1(val_true_groups, pred_groups)
        if f1 > best_f1:
            best_f1, best_tau = f1, float(tau)
    return best_tau, best_f1
