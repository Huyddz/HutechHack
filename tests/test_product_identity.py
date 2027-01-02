"""Release Gate: 21 regression cases (R01-R21) verifying parser + decision guards
with HIGH simulated probabilities (prob >= tau_high) so guards alone block false MATCHes.
"""
import pytest

from src.stage0_data.attr_extractor import (
    PARSER_SCHEMA_VERSION,
    build_unit_query_variants,
    clean_bytes_literal,
    evaluate_pair_decision,
    extract_attributes,
    extract_product_type,
    is_identity_sufficient,
    normalize_search_text,
)
from src.stage4_graph.post_process import graph_post_process


def _decide(t_u: str, t_v: str, prob: float = 0.95, tau_high: float = 0.75, tau_low: float = 0.40, must_not_link: bool = False, has_img: bool = False, has_txt: bool = True):
    au = extract_attributes(t_u)
    av = extract_attributes(t_v)
    ident = is_identity_sufficient(au, has_img=has_img, has_txt=has_txt)
    return au, av, evaluate_pair_decision(au, av, prob=prob, tau_high=tau_high, tau_low=tau_low, must_not_link=must_not_link, identity_ok=ident)


# --- Group 1: Product type & variants (R01-R06) ---
def test_R01_phone_vs_case_and_lens_protector():
    assert extract_product_type("Apple iPhone 11 Pro Max 256GB") == "phone"
    assert extract_product_type("Silicone Case for iPhone 8 Plus") == "accessory_case"
    assert extract_product_type("Camera Lens Protector Film for iPhone 11 Pro Max") == "lens_protector"
    assert extract_product_type("Nike Men Running Shoes Black") == "shoes"
    assert extract_product_type("Modern Wood Coffee Table Living Room") == "furniture"
    _, _, d_case = _decide("Apple iPhone 8 Plus 64GB", "Soft Case for iPhone 8 Plus")
    assert d_case["decision"] != "MATCH" and "TYPE_CONFLICT" in d_case["reason_codes"]
    _, _, d_lens = _decide("Apple iPhone 11 Pro Max 256GB", "iPhone 11 Pro Max Camera Lens Protector")
    assert d_lens["decision"] != "MATCH" and "TYPE_CONFLICT" in d_lens["reason_codes"]


def test_R02_64gb_vs_4g_64gb_no_conflict():
    au, av, d = _decide("Samsung Galaxy A50 64GB", "Samsung Galaxy A50 4G 64GB")
    assert d["decision"] == "MATCH", d
    assert "NETWORK_CONFLICT" not in d["reason_codes"]
    assert "WEIGHT_CONFLICT" not in d["reason_codes"]
    assert d["attr_status"]["network"] == 0
    # Opposite 4G vs 5G MUST conflict
    _, _, d_net = _decide("Samsung Galaxy A54 4G 128GB", "Samsung Galaxy A54 5G 128GB")
    assert d_net["decision"] != "MATCH" and "NETWORK_CONFLICT" in d_net["reason_codes"]


def test_R03_storage_conflict_and_ram_separation():
    _, _, d = _decide("Apple iPhone 15 64GB", "Apple iPhone 15 256GB")
    assert d["decision"] != "MATCH" and "STORAGE_CONFLICT" in d["reason_codes"]
    # RAM vs ROM must compare each dimension independently
    au, av, d_ram = _decide("Xiaomi Note 12 6GB RAM 128GB ROM", "Xiaomi Note 12 8GB RAM 128GB ROM")
    assert au["ram"] == 6.0 and au["storage"] == 128.0
    assert av["ram"] == 8.0 and av["storage"] == 128.0
    assert d_ram["decision"] != "MATCH" and "RAM_CONFLICT" in d_ram["reason_codes"]
    assert d_ram["attr_status"]["storage"] == 1


def test_R04_pro_vs_pro_max():
    au, av, d = _decide("Apple iPhone 11 Pro 256GB", "Apple iPhone 11 Pro Max 256GB")
    assert au["variant_tiers"] == {"pro"} and av["variant_tiers"] == {"pro_max"}
    assert d["decision"] != "MATCH" and "VARIANT_CONFLICT" in d["reason_codes"]


def test_R05_R06_galaxy_short_model_codes():
    for other in ("Samsung Galaxy S7 32GB", "Samsung Galaxy S9 64GB", "Samsung Galaxy J1"):
        au, av, d = _decide("Samsung Galaxy S10 128GB", other)
        assert "galaxys10" in au["model_codes"], au
        assert d["decision"] != "MATCH" and "MODEL_CONFLICT" in d["reason_codes"]
    # Also ensure compatibility clause brand on accessory does not leak into accessory brand
    acc = extract_attributes("Silicone Case for Apple iPhone 11 Pro")
    assert "apple" not in acc["brands"]


# --- Group 2: Brand, battery & packaging (R07-R12) ---
def test_R07_brand_conflict_nike_vs_klepe():
    _, _, d = _decide("Nike Running Shoes Air Zoom", "Klepe Running Shoes Black")
    assert d["decision"] != "MATCH" and "BRAND_CONFLICT" in d["reason_codes"]


def test_R08_R09_battery_mah_and_ah_equivalence():
    au, av, d_conf = _decide("Anker Powerbank 10000mAh", "Anker Powerbank 20000mAh")
    assert au["battery_mah"] == 10000.0 and "10000mah" not in au["model_codes"]
    assert d_conf["decision"] != "MATCH" and "BATTERY_CONFLICT" in d_conf["reason_codes"]
    # 10,000 mAh == 10 Ah
    _, _, d_eq = _decide("Anker Powerbank 10,000 mAh", "Anker Powerbank 10 Ah")
    assert d_eq["decision"] == "MATCH" and d_eq["attr_status"]["battery_mah"] == 1


def test_R10_units_per_pack_80ct_vs_110_count():
    au, av, d = _decide("Pampers Baby Wipes 80ct", "Pampers Baby Wipes 110 Count")
    assert au["units_per_pack"] == 80 and av["units_per_pack"] == 110
    assert d["decision"] != "MATCH" and "UNITS_PER_PACK_CONFLICT" in d["reason_codes"]


def test_R11_pack_of_1_vs_pack_of_2():
    au, av, d = _decide("Pampers Baby Wipes Pack of 1", "Pampers Baby Wipes Pack of 2")
    assert au["pack_count"] == 1 and av["pack_count"] == 2
    assert d["decision"] != "MATCH" and "PACK_CONFLICT" in d["reason_codes"]


def test_R12_mult_weight_1x500g_vs_12x500g():
    au, av, d = _decide("Kopiko Coffee 1 x 500g", "Kopiko Coffee 12 x 500g")
    assert au["pack_count"] == 1 and au["unit_weight_g"] == 500.0
    assert av["pack_count"] == 12 and av["unit_weight_g"] == 500.0
    assert d["decision"] != "MATCH" and "PACK_CONFLICT" in d["reason_codes"]


# --- Group 3: Retrieval normalization, identity, escapes & graph (R13-R21) ---
def test_R13_unit_equivalence_500g_vs_05kg():
    _, _, d = _decide("Kopiko Coffee 500g", "Kopiko Coffee 0.5kg")
    assert d["decision"] == "MATCH" and d["attr_status"]["weight"] == 1
    assert "500g" in normalize_search_text("Kopiko Coffee 0.5kg")
    assert "0.5kg" in build_unit_query_variants("Kopiko Coffee 0.5kg")[0]
    assert "0.5kg" in build_unit_query_variants("Kopiko Coffee 500g")[0]
    assert "220ml" in normalize_search_text("Milk 0.22L")


def test_R14_vietnamese_alias_dong_ho_thong_minh():
    assert normalize_search_text("đồng hồ thông minh") == "smartwatch"
    assert normalize_search_text("sạc dự phòng 10000mAh") == "powerbank 10000mAh"
    assert normalize_search_text("ốp lưng iPhone 15") == "phone case iPhone 15"


def test_R15_typo_smartwacth_m4_and_unwrapped_escape_decode():
    assert normalize_search_text("Smartwacth M4") == "smartwatch M4"
    # TC02 unwrapped hex escape (no b'...' wrapper)
    assert clean_bytes_literal(r"\xe2\x9d\xa4 RATU \xe2\x9d\xa4 Spray 150ML") == "❤ RATU ❤ Spray 150ML"
    # Plain text without escapes stays untouched
    assert clean_bytes_literal("Normal Title 128GB") == "Normal Title 128GB"


def test_R16_insufficient_identity_blocks_auto_match():
    for q in ("watch", "coffee 500g", "power bank 10000mah"):
        qa = extract_attributes(q)
        # Note: "10000mah" is NOT a model code -> power bank 10000mah stays insufficient
        assert not is_identity_sufficient(qa, has_img=False, has_txt=True), (q, qa)
    _, _, d = _decide("watch", "Smartwatch M4 Original", prob=0.95)
    assert d["decision"] == "NEEDS_REVIEW" and "INSUFFICIENT_IDENTITY" in d["reason_codes"]


def test_R17_empty_or_absent_query_handled():
    assert extract_attributes("")["product_type"] is None
    assert not is_identity_sufficient(extract_attributes(""), has_img=False, has_txt=True)


def test_R18_must_not_link_blocks_even_at_prob_099():
    _, _, d = _decide("Apple iPhone 15 128GB", "Apple iPhone 15 128GB", prob=0.99, must_not_link=True)
    assert d["decision"] == "REJECTED_FEEDBACK" and "MUST_NOT_LINK" in d["reason_codes"]


def test_R19_graph_triangle_abc_and_fallback_lock():
    # A-B high, B-C high, A-C conflicted cannot-link (even under prune_cap < 1.0)
    preds = {("A", "B"): 0.90, ("B", "A"): 0.90, ("B", "C"): 0.80, ("C", "B"): 0.80}
    conflicts = {("A", "C")}
    groups = graph_post_process(preds, conflicts, ["A", "B", "C"], tau=0.75, tau_soft=0.35, prune_conflicts=True, prune_cap=0.95)
    assert "C" not in groups["A"]
    # Also ensure isolated C is NOT re-attached to A-B via tau_soft fallback
    preds2 = {("A", "B"): 0.90, ("B", "A"): 0.90, ("B", "C"): 0.60, ("C", "B"): 0.60}
    groups2 = graph_post_process(preds2, {("A", "C")}, ["A", "B", "C"], tau=0.75, tau_soft=0.35, prune_conflicts=True, prune_cap=0.50)
    assert "C" not in groups2["A"]


def test_R20_one_sided_missing_attr_is_unknown_not_conflict():
    _, _, d = _decide("Apple iPhone 15 128GB", "Apple iPhone 15 Official", prob=0.90)
    assert d["attr_status"]["storage"] == 0
    assert d["decision"] == "MATCH" and d["decision_conflicts"] == 0


def test_R21_three_modalities_and_schema_version():
    assert PARSER_SCHEMA_VERSION == "2.0"
    # Image-only is identity-sufficient
    assert is_identity_sufficient(extract_attributes(""), has_img=True, has_txt=False)
    # Clean (image + text) is identity-sufficient
    assert is_identity_sufficient(extract_attributes("watch"), has_img=True, has_txt=True)
    # Text-only short generic is NOT identity-sufficient
    assert not is_identity_sufficient(extract_attributes("watch"), has_img=False, has_txt=True)


def test_R22_base_vs_pro_and_charger_vs_cable_and_vi_lit():
    # Base vs Pro on the same host phone model must NOT auto-match
    _, _, d_pro = _decide("Apple iPhone 15 128GB Black", "Apple iPhone 15 Pro 128GB Black", prob=0.95)
    assert d_pro["decision"] != "MATCH" and "VARIANT_CONFLICT" in d_pro["reason_codes"]

    # Charger vs Cable must be separated into distinct accessory product types
    assert extract_product_type("Anker USB-C Charger 65W GaN") == "accessory_charger"
    assert extract_product_type("Anker USB-C Cable 65W 2m") == "accessory_cable"
    _, _, d_cc = _decide("Anker USB-C Charger 65W GaN", "Anker USB-C Cable 65W 2m", prob=0.92)
    assert d_cc["decision"] != "MATCH" and "TYPE_CONFLICT" in d_cc["reason_codes"]

    # Vietnamese volume unit "Lít" with decimal comma normalizes to ml
    au = extract_attributes("Sữa tươi Vinamilk 1,5 Lít")
    av = extract_attributes("Sữa tươi Vinamilk 1500ml")
    assert au["volume_all"] == [1500.0] and av["volume_all"] == [1500.0]


def test_R23_correlation_cluster_blocks_hard_conflict_bridge():
    from src.stage4_graph.post_process import correlation_cluster_post_process

    preds = {("A", "B"): 0.95, ("B", "A"): 0.95, ("B", "C"): 0.95, ("C", "B"): 0.95, ("A", "C"): 0.85, ("C", "A"): 0.85}
    # Strict cannot-link mode prevents snowball bridging across A-C conflict
    groups_strict = correlation_cluster_post_process(
        preds, {("A", "C")}, ["A", "B", "C"], tau_edge=0.75, tau_merge=0.45,
        conflict_penalty=0.12, block_hard_conflicts=True,
    )
    assert "C" not in groups_strict["A"]
