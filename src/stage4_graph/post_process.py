from collections import defaultdict
import networkx as nx
import numpy as np

from src.stage0_data.metrics import compute_rowwise_f1


def _canon(u, v):
    return (u, v) if u < v else (v, u)


def _build_sym_edges(
    directed_preds: dict[tuple, float],
    conflict_pairs: set[tuple],
    missing_reverse: float | None = None,
) -> tuple[list[tuple], set[tuple]]:
    canon_conflicts = {_canon(a, b) for a, b in conflict_pairs}
    edges = []
    seen = set()
    for (u, v), p_uv in directed_preds.items():
        if u == v:
            continue
        pair = _canon(u, v)
        if pair in seen:
            continue
        seen.add(pair)
        p_vu = directed_preds.get((v, u), p_uv if missing_reverse is None else missing_reverse)
        p_sym = 0.5 * (p_uv + p_vu)
        edges.append((pair[0], pair[1], float(p_sym), pair in canon_conflicts))
    return edges, canon_conflicts


def graph_post_process(
    directed_preds: dict[tuple, float],
    conflict_pairs: set[tuple],
    all_pids: list,
    tau: float = 0.55,
    tau_soft: float | None = None,
    prune_conflicts: bool = True,
    prune_cap: float = 1.0,
    missing_reverse: float | None = None,
) -> dict:
    """Reciprocal averaging, threshold filtering, conflict-aware min-cut (with optional cap), and isolated fallback."""
    G = nx.Graph()
    G.add_nodes_from(all_pids)
    edges, canon_conflicts = _build_sym_edges(directed_preds, conflict_pairs, missing_reverse=missing_reverse)

    adj_candidates: dict = defaultdict(list)
    for a, b, p_sym, _ in edges:
        if tau_soft is not None and p_sym >= tau_soft:
            adj_candidates[a].append((b, p_sym))
            adj_candidates[b].append((a, p_sym))
        if p_sym >= tau:
            G.add_edge(a, b, weight=p_sym)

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
                    if subG[weakest_edge[0]][weakest_edge[1]]["weight"] >= prune_cap:
                        break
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
                    # Never let isolated fallback re-link a hard-conflicted or must_not_link pair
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


def correlation_cluster_post_process(
    directed_preds: dict[tuple, float],
    conflict_pairs: set[tuple],
    all_pids: list,
    tau_edge: float = 0.70,
    tau_merge: float = 0.40,
    tau_iso_pair: float = 0.38,
    tau_iso_attach: float = 0.40,
    conflict_penalty: float = 0.10,
    max_cluster_size: int = 50,
    missing_reverse: float = 0.0,
    block_hard_conflicts: bool = False,
) -> dict:
    """Conflict-Aware Average-Linkage HAC / Correlation Clustering preventing snowballing and false conflict cuts."""
    edges, canon_conflicts = _build_sym_edges(directed_preds, conflict_pairs, missing_reverse=missing_reverse)
    return _correlation_cluster_from_edges(
        edges, all_pids,
        tau_edge=tau_edge, tau_merge=tau_merge,
        tau_iso_pair=tau_iso_pair, tau_iso_attach=tau_iso_attach,
        conflict_penalty=conflict_penalty, max_cluster_size=max_cluster_size,
        canon_conflicts=canon_conflicts if block_hard_conflicts else None,
    )


def _correlation_cluster_from_edges(
    edges: list[tuple],
    all_pids: list,
    tau_edge: float = 0.70,
    tau_merge: float = 0.40,
    tau_iso_pair: float = 0.38,
    tau_iso_attach: float = 0.40,
    conflict_penalty: float = 0.10,
    max_cluster_size: int = 50,
    canon_conflicts: set[tuple] | None = None,
) -> dict:
    p_map: dict[tuple, float] = {}
    cand_edges: list[tuple[float, object, object]] = []
    adj: dict = defaultdict(list)
    min_keep = min(tau_edge, tau_iso_pair, tau_iso_attach)
    hard_c = canon_conflicts or set()

    def _has_cross_conflict(ma: list, mb: list) -> bool:
        if not hard_c:
            return False
        for x in ma:
            for y in mb:
                if _canon(x, y) in hard_c:
                    return True
        return False

    for a, b, p, is_hc in edges:
        pe = max(0.0, p - (conflict_penalty if is_hc else 0.0))
        if pe >= 0.03:
            p_map[(a, b)] = pe
        if pe >= min_keep * 0.8:
            adj[a].append((b, pe))
            adj[b].append((a, pe))
        if pe >= tau_edge and not (hard_c and _canon(a, b) in hard_c):
            cand_edges.append((pe, a, b))
    cand_edges.sort(key=lambda x: -x[0])

    parent = {u: u for u in all_pids}
    members = {u: [u] for u in all_pids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p, a, b in cand_edges:
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        ma, mb = members[ra], members[rb]
        la, lb = len(ma), len(mb)
        if la + lb > max_cluster_size:
            continue
        if _has_cross_conflict(ma, mb):
            continue
        if la >= 2 and lb >= 2:
            cross_sum = sum(p_map.get(_canon(x, y), 0.0) for x in ma for y in mb)
            if (cross_sum / (la * lb)) < tau_merge:
                continue
        elif (la == 1 and lb >= 3) or (lb == 1 and la >= 3):
            cross_sum = sum(p_map.get(_canon(x, y), 0.0) for x in ma for y in mb)
            if (cross_sum / (la * lb)) < 0.5 * tau_merge:
                continue
        if la < lb:
            ra, rb = rb, ra
            ma, mb = mb, ma
        parent[rb] = ra
        ma.extend(mb)
        del members[rb]

    iso_pairs = []
    for a, b, p, is_hc in edges:
        pe = max(0.0, p - (conflict_penalty if is_hc else 0.0))
        if pe >= tau_iso_pair and not (hard_c and _canon(a, b) in hard_c):
            ra, rb = find(a), find(b)
            if ra != rb and len(members[ra]) == 1 and len(members[rb]) == 1:
                iso_pairs.append((pe, a, b))
    iso_pairs.sort(key=lambda x: -x[0])
    for _, a, b in iso_pairs:
        ra, rb = find(a), find(b)
        if ra != rb and len(members[ra]) == 1 and len(members[rb]) == 1:
            parent[rb] = ra
            members[ra].append(b)
            del members[rb]

    for u in all_pids:
        ru = find(u)
        if len(members[ru]) == 1 and adj[u]:
            for v, pe in sorted(adj[u], key=lambda x: -x[1]):
                if pe < tau_iso_attach:
                    break
                rv = find(v)
                if rv != ru and len(members[rv]) + 1 <= max_cluster_size and not _has_cross_conflict([u], members[rv]):
                    parent[ru] = rv
                    members[rv].append(u)
                    del members[ru]
                    break

    pred_groups = {}
    for comp in members.values():
        s = set(comp)
        for pid in comp:
            pred_groups[pid] = s
    return pred_groups


def expected_f1_post_process(
    directed_preds: dict[tuple, float],
    all_pids: list,
    tau_min: float = 0.03,
    min_fallback: float = 0.15,
    missing_reverse: float = 0.0,
) -> dict:
    """Direct per-row Expected Row-wise F1 Maximization on calibrated probabilities."""
    edges, _ = _build_sym_edges(directed_preds, set(), missing_reverse=missing_reverse)
    adj: dict = defaultdict(list)
    for a, b, p, _ in edges:
        if p >= tau_min:
            adj[a].append((b, p))
            adj[b].append((a, p))

    groups = {}
    for u in all_pids:
        nbrs = sorted(adj.get(u, ()), key=lambda x: -x[1])
        if not nbrs:
            groups[u] = {u}
            continue
        ps = np.array([x[1] for x in nbrs], dtype=np.float64)
        exp_t = 1.0 + ps.sum()
        best_k, best_ef1 = 0, 2.0 / (1.0 + exp_t)
        cum = 0.0
        for k, pk in enumerate(ps, start=1):
            cum += pk
            ef1 = 2.0 * (1.0 + cum) / ((1.0 + k) + exp_t)
            if ef1 > best_ef1:
                best_ef1, best_k = ef1, k
        if best_k == 0 and ps[0] >= min_fallback:
            best_k = 1
        groups[u] = {u} | {nbrs[i][0] for i in range(best_k)}
    return groups


def tune_threshold(
    val_directed_preds: dict[tuple, float],
    val_conflicts: set[tuple],
    val_true_groups: dict,
    all_val_pids: list,
    tau_min: float = 0.30,
    tau_max: float = 0.90,
    tau_steps: int = 25,
    tau_soft: float | None = None,
    prune_conflicts: bool = True,
    prune_cap: float = 1.0,
    missing_reverse: float | None = None,
) -> tuple[float, float]:
    """Grid-search threshold tau on Validation Row-wise F1 (pre-filtered for speed)."""
    best_tau, best_f1 = 0.5, -1.0
    min_keep = min(tau_min, tau_soft if tau_soft is not None else tau_min)
    filtered_preds = {k: v for k, v in val_directed_preds.items() if v >= min_keep * 0.5}
    for tau in np.linspace(tau_min, tau_max, tau_steps):
        pred_groups = graph_post_process(
            filtered_preds,
            val_conflicts,
            all_val_pids,
            tau=float(tau),
            tau_soft=tau_soft,
            prune_conflicts=prune_conflicts,
            prune_cap=prune_cap,
            missing_reverse=missing_reverse,
        )
        f1 = compute_rowwise_f1(val_true_groups, pred_groups)
        if f1 > best_f1:
            best_f1, best_tau = f1, float(tau)
    return best_tau, best_f1


def tune_correlation_clustering(
    val_directed_preds: dict[tuple, float],
    val_conflicts: set[tuple],
    val_true_groups: dict,
    all_val_pids: list,
    missing_reverse: float = 0.0,
) -> tuple[dict, float]:
    """Grid-search Conflict-Aware Correlation Clustering hyperparameters on Validation Row-wise F1."""
    edges, _ = _build_sym_edges(val_directed_preds, val_conflicts, missing_reverse=missing_reverse)
    best_f1 = -1.0
    best_params = {
        "tau_edge": 0.70, "tau_merge": 0.40,
        "tau_iso_pair": 0.38, "tau_iso_attach": 0.40,
        "conflict_penalty": 0.10,
    }
    for te in (0.60, 0.65, 0.70, 0.75, 0.80):
        for tm in (0.30, 0.35, 0.40, 0.45):
            if tm > te:
                continue
            for tiso in (0.30, 0.38, 0.45):
                for cp in (0.0, 0.08, 0.12):
                    g = _correlation_cluster_from_edges(
                        edges, all_val_pids,
                        tau_edge=te, tau_merge=tm,
                        tau_iso_pair=tiso, tau_iso_attach=tiso,
                        conflict_penalty=cp,
                    )
                    f1 = compute_rowwise_f1(val_true_groups, g)
                    if f1 > best_f1:
                        best_f1 = f1
                        best_params = {
                            "tau_edge": te, "tau_merge": tm,
                            "tau_iso_pair": tiso, "tau_iso_attach": tiso,
                            "conflict_penalty": cp,
                        }
    return best_params, best_f1
