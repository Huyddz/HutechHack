"""Shift-left tests for unified Shopee-schema dataset builder (Union-Find, zero leakage, zero fake groups)."""
from scripts.build_unified_dataset import _stable_fold, assign_union_find_groups_and_folds


def test_union_find_merges_transitive_positives_and_separates_components():
    pos = [("a", "b"), ("b", "c"), ("x", "y")]
    p2g, p2f = assign_union_find_groups_and_folds(pos, prefix="abo", n_folds=5)
    assert p2g["a"] == p2g["b"] == p2g["c"]
    assert p2g["x"] == p2g["y"]
    assert p2g["a"] != p2g["x"]
    # Zero cross-fold leakage within any component
    assert p2f["a"] == p2f["b"] == p2f["c"]
    assert p2f["x"] == p2f["y"]
    # Never sets label_group == posting_id
    for pid, grp in p2g.items():
        assert pid != grp and grp.startswith("abo_g_")
    # Deterministic across calls
    assert _stable_fold("abo_g_00001") == _stable_fold("abo_g_00001")
