"""Build a complete, leak-free, Shopee-schema unified dataset across all 4 real sources
(Shopee + PriceRunner + ABO + ProMaPen = 84,605 items) aligned 1:1 with real embeddings.

Guarantees:
  - ZERO TruncatedSVD/synthetic embeddings (aligns strictly to real gallery_*_emb.npy).
  - NEVER sets label_group = posting_id (uses Union-Find on label==1 positive edges for ABO/ProMaPen;
    negative-only/ungrouped nodes keep label_group = None).
  - ZERO group leakage across folds (every label_group resides in exactly one fold).
  - Exports explicit pairwise labels (unified_labeled_pairs.parquet) for ABO/ProMaPen so training
    never treats missing edges in sparse pair graphs as fake negatives.
  - Refreshable Schema v2.0 attributes (PARSER_SCHEMA_VERSION = "2.0").
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.stage0_data.attr_extractor import PARSER_SCHEMA_VERSION, extract_attributes_df, normalize_search_text


class _UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _stable_fold(group_key: str, n_folds: int = 5) -> int:
    digest = hashlib.blake2b(group_key.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little") % n_folds


def assign_union_find_groups_and_folds(
    pos_edges: list[tuple[str, str]],
    prefix: str,
    n_folds: int = 5,
) -> tuple[dict[str, str], dict[str, int]]:
    """Build deterministic connected-component label_groups from positive edges only."""
    uf = _UnionFind()
    for u, v in pos_edges:
        uf.union(u, v)
    comp_members: dict[str, list[str]] = {}
    for node in sorted(uf.parent.keys()):
        root = uf.find(node)
        comp_members.setdefault(root, []).append(node)

    pid_to_group: dict[str, str] = {}
    pid_to_fold: dict[str, int] = {}
    for idx, (_, members) in enumerate(sorted(comp_members.items(), key=lambda kv: kv[0])):
        if len(members) < 2:
            continue
        grp = f"{prefix}_g_{idx:05d}"
        f = _stable_fold(grp, n_folds=n_folds)
        for m in members:
            pid_to_group[m] = grp
            pid_to_fold[m] = f
    return pid_to_group, pid_to_fold


def _build_promapen_url_to_pid() -> dict[str, str]:
    """Match build_all_gallery.py deterministic promapen_<i> mapping (sorted unique IDs)."""
    ids: set[str] = set()
    for split in ("train", "test"):
        p = ROOT / f"data/processed/promapen_{split}_pairs.parquet"
        if not p.exists():
            continue
        d = pd.read_parquet(p, columns=["id1", "id2"])
        ids.update(d["id1"].fillna("").astype(str).tolist())
        ids.update(d["id2"].fillna("").astype(str).tolist())
    ids.discard("")
    return {raw_id: f"promapen_{i}" for i, raw_id in enumerate(sorted(ids))}


def build_unified_dataset(
    art_dir: Path = Path("models/productmatch_deploy_v3"),
    out_dir: Path = Path("data/processed/unified_v6"),
    n_folds: int = 5,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    gal_path = art_dir / "gallery.parquet"
    df = pd.read_parquet(gal_path).copy()
    txt_emb = np.load(art_dir / "gallery_txt_emb.npy")
    img_emb = np.load(art_dir / "gallery_img_emb.npy")

    # Guard: exact alignment with real embeddings (zero TruncatedSVD)
    assert len(df) == len(txt_emb) == len(img_emb), (len(df), len(txt_emb), len(img_emb))
    assert (np.linalg.norm(txt_emb, axis=1) > 1e-5).all(), "Zero/missing real E5 text embeddings found!"

    # Normalize Shopee/PriceRunner existing label_groups with source prefixes to prevent cross-source collisions
    df["posting_id"] = df["posting_id"].astype(str)
    df["source"] = df["source"].fillna("shopee").astype(str)
    for src_name, pref in (("shopee", "sh_g_"), ("pricerunner", "pr_g_")):
        m = (df["source"] == src_name) & df["label_group"].notna()
        df.loc[m, "label_group"] = df.loc[m, "label_group"].map(
            lambda x, p=pref: str(x) if str(x).startswith(p) else f"{p}{x}"
        )
    pid_to_idx = {pid: i for i, pid in enumerate(df["posting_id"].tolist())}

    # Ensure Schema v2.0 attributes (including plural 'coffee tables' fix)
    titles = df["title"].fillna("").astype(str).tolist()
    df["title_normalized"] = [normalize_search_text(t) for t in titles]
    attr_df = extract_attributes_df(df)
    for k in ("storage", "ram", "weight", "volume", "pack", "battery_mah", "units_per_pack", "pack_count", "unit_weight_g", "unit_volume_ml"):
        df[k] = attr_df[k].values
    for k in ("storage_all", "ram_all", "weight_all", "volume_all", "pack_all", "battery_mah_all", "units_per_pack_all", "pack_count_all", "unit_weight_g_all", "unit_volume_ml_all"):
        df[k] = ["|".join(str(v) for v in xs) for xs in attr_df[k]]
    for k in ("variant_tiers", "network_tiers", "tiers", "model_codes", "brands"):
        df[k] = ["|".join(xs) for xs in attr_df[k]]
    df["product_type"] = [pt or "" for pt in attr_df["product_type"]]
    df["attr_schema_version"] = PARSER_SCHEMA_VERSION
    df["emb_source"] = np.where(df["source"] == "shopee", "oof_shopee", "fold0_real")

    # Build Union-Find label_groups + leak-free folds for ABO and ProMaPen
    pair_rows: list[dict] = []
    pm_map = _build_promapen_url_to_pid()

    # Source configs: (name, lcol, rcol, id_mapper, extra_col)
    pair_specs = [
        ("abo", "left_item_id", "right_item_id", lambda x: f"abo_{x}", "hardness"),
        ("promapen", "id1", "id2", lambda x: pm_map.get(x, ""), "match_type"),
    ]
    pair_stats = {}
    for src_name, lcol, rcol, map_fn, meta_col in pair_specs:
        dfs = []
        for split in ("train", "test"):
            p = ROOT / f"data/processed/{src_name}_{split}_pairs.parquet"
            if p.exists():
                sub = pd.read_parquet(p)
                sub["orig_split"] = split
                dfs.append(sub)
        if not dfs:
            continue
        all_p = pd.concat(dfs, ignore_index=True)

        # Union-Find ONLY on positive edges (label == 1)
        pos_edges: list[tuple[str, str]] = []
        mapped_pairs: list[tuple[str, str, int, str, str]] = []
        for r in all_p.itertuples(index=False):
            pu = map_fn(str(getattr(r, lcol)))
            pv = map_fn(str(getattr(r, rcol)))
            if not pu or not pv or pu == pv or pu not in pid_to_idx or pv not in pid_to_idx:
                continue
            lbl = int(getattr(r, "label"))
            meta_val = str(getattr(r, meta_col, "") or "")
            mapped_pairs.append((pu, pv, lbl, meta_val, str(getattr(r, "orig_split"))))
            if lbl == 1:
                pos_edges.append((pu, pv))

        p2g, p2f = assign_union_find_groups_and_folds(pos_edges, prefix=src_name, n_folds=n_folds)

        # Write connected-component groups back onto df (ungrouped remain None!)
        for pid, grp in p2g.items():
            row_i = pid_to_idx[pid]
            df.iat[row_i, df.columns.get_loc("label_group")] = grp
            df.iat[row_i, df.columns.get_loc("fold")] = p2f[pid]

        # Assign folds deterministically to negative-only nodes without inventing fake label_groups
        src_mask = df["source"] == src_name
        for row_i in np.flatnonzero(src_mask.to_numpy()):
            pid = df.iat[row_i, df.columns.get_loc("posting_id")]
            if pid not in p2f:
                df.iat[row_i, df.columns.get_loc("fold")] = _stable_fold(pid, n_folds=n_folds)

        # Export explicit pairs; drop cross-fold negative edges to keep zero leakage
        kept, dropped_cross_fold = 0, 0
        seen_pair: set[tuple[str, str]] = set()
        for pu, pv, lbl, meta_val, orig_split in mapped_pairs:
            canon = (pu, pv) if pu < pv else (pv, pu)
            if canon in seen_pair:
                continue
            seen_pair.add(canon)
            iu, iv = pid_to_idx[pu], pid_to_idx[pv]
            fu = int(df.iat[iu, df.columns.get_loc("fold")])
            fv = int(df.iat[iv, df.columns.get_loc("fold")])
            if lbl == 1:
                assert fu == fv, f"Positive pair leaked across folds: {pu} ({fu}) vs {pv} ({fv})"
            elif fu != fv:
                dropped_cross_fold += 1
                continue
            pair_rows.append({
                "u": iu,
                "v": iv,
                "posting_id_u": pu,
                "posting_id_v": pv,
                "source": src_name,
                "label": lbl,
                "fold": fu,
                "meta": meta_val,
                "orig_split": orig_split,
            })
            kept += 1
        pair_stats[src_name] = {
            "uf_groups": len(set(p2g.values())),
            "grouped_items": len(p2g),
            "explicit_pairs_kept": kept,
            "dropped_cross_fold_negs": dropped_cross_fold,
            "pos_pairs": sum(1 for r in pair_rows if r["source"] == src_name and r["label"] == 1),
            "neg_pairs": sum(1 for r in pair_rows if r["source"] == src_name and r["label"] == 0),
        }

    # Normalize label_group dtype to nullable string (strictly pd.notna so NaN never becomes "nan")
    df["label_group"] = df["label_group"].map(lambda x: str(x) if (x is not None and pd.notna(x) and str(x) not in ("", "None", "nan")) else None)
    df["fold"] = df["fold"].astype(np.int16)

    # Hard release-gate assertions
    grouped = df[df["label_group"].notna()]
    singleton_id_ratio = float((grouped["label_group"] == grouped["posting_id"]).mean())
    assert singleton_id_ratio == 0.0, f"Found fake label_group==posting_id rows: {singleton_id_ratio:.4%}"
    max_folds = int(grouped.groupby("label_group")["fold"].nunique().max())
    assert max_folds == 1, f"Cross-fold group leakage detected: max_folds_per_group={max_folds}"

    items_out = out_dir / "unified_items_84k.parquet"
    pairs_out = out_dir / "unified_labeled_pairs.parquet"
    df.to_parquet(items_out, index=False)
    pairs_df = pd.DataFrame(pair_rows)
    pairs_df.to_parquet(pairs_out, index=False)

    report = {
        "attr_schema_version": PARSER_SCHEMA_VERSION,
        "total_items": int(len(df)),
        "by_source": {k: int(v) for k, v in df["source"].value_counts().to_dict().items()},
        "has_img_by_source": {k: int(v) for k, v in df.groupby("source")["has_img"].sum().to_dict().items()},
        "grouped_items_by_source": {k: int(v) for k, v in df.groupby("source")["label_group"].apply(lambda s: s.notna().sum()).to_dict().items()},
        "emb_source_counts": {k: int(v) for k, v in df["emb_source"].value_counts().to_dict().items()},
        "label_group_eq_posting_id_ratio": singleton_id_ratio,
        "max_folds_per_group": max_folds,
        "pair_sources": pair_stats,
        "total_explicit_pairs": int(len(pairs_df)),
        "outputs": {
            "items": str(items_out),
            "pairs": str(pairs_out),
        },
    }
    (out_dir / "dataset_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    # Also sync updated Schema v2.0 attributes (including plural 'coffee tables') back into live gallery.parquet
    df.to_parquet(gal_path, index=False)
    print(json.dumps(report, indent=2))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art-dir", type=Path, default=Path("models/productmatch_deploy_v3"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed/unified_v6"))
    args = ap.parse_args()
    build_unified_dataset(args.art_dir, args.out_dir)


if __name__ == "__main__":
    main()
