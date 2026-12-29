from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import yaml

from src.stage0_data.attr_extractor import (
    clean_bytes_literal,
    compare_product_type,
    extract_attributes,
    extract_attributes_df,
    extract_product_type,
    has_near_miss_code,
    normalize_search_text,
)
from src.stage0_data.metrics import compute_pair_metrics, compute_recall_at_k, compute_rowwise_f1
from src.stage0_data.noise_simulator import simulate_noise
from src.stage0_data.split import make_folds
from src.stage1_encoders.tfidf_encoder import encode_tfidf
from src.stage2_retrieval.candidate_gen import (
    build_multimodal_embeddings,
    generate_candidates,
    generate_candidates_with_context,
    hamming_distance,
)
from src.stage2_retrieval.query_expansion import alpha_query_expansion
from src.stage3_rerank.aa_hnm import sample_aa_hnm
from src.stage3_rerank.feat_eng import FEAT_COLS, build_features_df, compare_numeric_attr
from src.stage3_rerank.graph_meta import build_graph_meta_features, predict_graph_meta, train_graph_meta_stacker
from src.stage3_rerank.modality_dropout import apply_modality_dropout
from src.stage4_graph.post_process import (
    correlation_cluster_post_process,
    expected_f1_post_process,
    graph_post_process,
)
from run_ablation import run_ablation


def test_attr_extraction_and_unit_normalization():
    a1 = extract_attributes("Kopiko 1kg WH-1000XM4 5G 128GB")
    a2 = extract_attributes("Kopiko 1000gr WH1000XM4 5g 0.125TB")
    assert a1["weight"] == 1000.0
    assert a2["weight"] == 1000.0
    assert a1["storage"] == 128.0
    assert a2["storage"] == 128.0
    assert "5g" in a1["tiers"]
    assert "wh1000xm4" in a1["model_codes"]
    assert compare_numeric_attr(1000.0, 995.0, tol=0.02) == 1
    assert compare_numeric_attr(128.0, 256.0, tol=0.02) == -1
    assert compare_numeric_attr(128.0, None) == 0

    # V2/V4 merged Stage 0 checks (zero torch dependency)
    phone = extract_attributes("Samsung Galaxy A54 5G 8GB/128GB 4G Dual SIM")
    assert phone["weight"] is None and len(phone["weight_all"]) == 0
    assert 8.0 in phone["storage_vals"] and 128.0 in phone["storage_vals"]
    assert compare_numeric_attr(phone["storage_all"], [128.0]) == 1
    assert clean_bytes_literal("b\"JOHNSON'S Baby Powder 300 gr\"") == "JOHNSON'S Baby Powder 300 gr"
    assert normalize_search_text("Smartwacth M4 Smart Watch blutooth chager ear buds head phone") == "smartwatch M4 smartwatch bluetooth charger earbuds headphone"
    assert extract_product_type("Smart watch M4") == "watch"
    assert extract_product_type("HTC Smart Mobile Phone") == "phone"
    assert extract_product_type("Strap Pengganti Silicone Apple Watch 42mm") == "watch_strap"
    assert compare_product_type("watch", "phone") == -1
    assert compare_product_type("watch", "watch") == 1
    assert compare_product_type("watch", None) == 0
    assert has_near_miss_code({"g304"}, {"g305"}) == 1
    assert has_near_miss_code({"g304"}, {"g304"}) == 0


def test_models_def_helpers_if_torch_available():
    pytest.importorskip("torch")
    from models_def import (
        compare_num_sets,
        compare_product_type as md_compare_product_type,
        decode_bytes_literal,
        extract_product_type as md_extract_product_type,
        is_hf_siglip,
        normalize_search_text as md_normalize_search_text,
        parse_attributes_dict,
        query_token_stats,
    )

    pa = parse_attributes_dict("Cream 500g net (shipping 1200g)")
    pb = parse_attributes_dict("Cream 500gr")
    assert pa["weight_all"] == [500.0, 1200.0]
    assert compare_num_sets(pa["weight_all"], pb["weight_all"]) == 1
    assert compare_num_sets([500.0], [1000.0]) == -1
    assert compare_num_sets([], [500.0]) == 0
    assert is_hf_siglip("google/siglip2-base-patch16-224") and not is_hf_siglip("convnext_small.fb_in22k_ft_in1k")
    assert decode_bytes_literal("b\"JOHNSON'S Baby Powder 300 gr\"") == "JOHNSON'S Baby Powder 300 gr"
    assert md_normalize_search_text("Smartwacth M4 Smart Watch blutooth chager ear buds head phone") == "smartwatch M4 smartwatch bluetooth charger earbuds headphone"
    assert md_extract_product_type("Smart watch M4") == "watch"
    assert md_compare_product_type("watch", "phone") == -1
    q_len, cov = query_token_stats("smart watch m4", "Smartwatch M4 Original Band")
    assert q_len == 2 and cov == 1.0
    _, cov_bad = query_token_stats("smart watch", "HTC Smart Mobile Phone")
    assert cov_bad == 0.0


def test_group_split_no_leakage():
    rows = []
    for g in range(15):
        size = 2 + (g % 4) * 2
        for k in range(size):
            rows.append({"posting_id": f"p_{g}_{k}", "label_group": f"g_{g}", "title": "item"})
    df = make_folds(pd.DataFrame(rows), n_splits=5, seed=42)
    assert (df.groupby("label_group")["fold"].nunique() == 1).all()


def test_metrics_and_noise():
    true_groups = {"a": {"a", "b"}, "b": {"a", "b"}, "c": {"c"}}
    pred_groups = {"a": {"a", "b"}, "b": {"a", "b"}, "c": {"c"}}
    assert compute_rowwise_f1(true_groups, pred_groups) == pytest.approx(1.0)
    assert compute_pair_metrics(true_groups, {"a": {"a"}, "b": {"b"}, "c": {"c"}})["pair_f1"] == 0.0
    assert compute_recall_at_k(true_groups, {"a": {"b"}, "b": {"a"}, "c": set()}) == pytest.approx(1.0)

    noisy = simulate_noise(pd.DataFrame({"title": ["iphone 15 pro 256gb"] * 20}), 0.5, 0.5, seed=7)
    assert noisy["is_img_dropped"].sum() > 0
    assert (noisy["is_txt_corrupted"] == 1).any()


def test_arcface_if_torch_available():
    torch = pytest.importorskip("torch")
    from src.stage1_encoders.arcface_loss import SubCenterArcFace

    head = SubCenterArcFace(in_dim=16, num_classes=4, k_sub=3)
    x = torch.randn(6, 16, requires_grad=True)
    y = torch.tensor([0, 1, 2, 3, 0, 1])
    loss = head(x, y)
    loss.backward()
    assert loss.item() > 0 and x.grad is not None


def test_retrieval_rerank_and_conflict_pruning():
    preds = {
        ("a1", "a2"): 0.90,
        ("a2", "a1"): 0.90,
        ("a2", "b1"): 0.60,
        ("b1", "a2"): 0.60,
        ("b1", "b2"): 0.92,
        ("b2", "b1"): 0.92,
    }
    conflicts = {("a2", "b1"), ("a1", "b1")}
    groups = graph_post_process(preds, conflicts, ["a1", "a2", "b1", "b2"], tau=0.55)
    assert groups["a1"] == {"a1", "a2"}
    assert groups["b1"] == {"b1", "b2"}

    groups_cc = correlation_cluster_post_process(
        preds, conflicts, ["a1", "a2", "b1", "b2"],
        tau_edge=0.55, tau_merge=0.35, conflict_penalty=0.10,
    )
    assert groups_cc["a1"] == {"a1", "a2"}
    assert groups_cc["b1"] == {"b1", "b2"}

    groups_ef1 = expected_f1_post_process(preds, ["a1", "a2", "b1", "b2"])
    assert "a2" in groups_ef1["a1"] and "b2" in groups_ef1["b1"]

    preds_iso = {("a1", "a2"): 0.9, ("a2", "a1"): 0.9, ("c1", "a2"): 0.48, ("a2", "c1"): 0.48}
    groups_iso = graph_post_process(preds_iso, {("a2", "c1")}, ["a1", "a2", "c1"], tau=0.55, tau_soft=0.45)
    assert groups_iso["c1"] == {"c1"}


def test_stage2_stage3_primitives():
    rng = np.random.default_rng(0)
    E_img = rng.normal(size=(8, 16)).astype(np.float32)
    E_img /= np.linalg.norm(E_img, axis=1, keepdims=True)
    E_txt = E_img.copy()
    titles = ["iphone 15 128gb pro"] * 4 + ["iphone 15 256gb pro"] * 4
    E_tfidf, X_w, X_c = encode_tfidf(titles, word_max_features=100, char_max_features=100, return_components=True)
    phash = ["000000000000000f"] * 4 + ["fffffffffffffff0"] * 4
    assert hamming_distance(phash[0], phash[4]) == 64

    E_qe = alpha_query_expansion(E_img, k=2, alpha=3.0, tau_qe=0.5)
    assert np.allclose(np.linalg.norm(E_qe, axis=1), 1.0, atol=1e-5)

    E_mm = build_multimodal_embeddings(E_qe, E_txt)
    cands, ctx = generate_candidates_with_context(
        E_qe, E_txt, E_tfidf, phash, K_img=3, K_txt=3, K_tfidf=3, K_mm=3, E_mm=E_mm, max_hamming=4
    )
    attrs = extract_attributes_df(pd.DataFrame({"title": titles})).to_dict(orient="records")
    labels = [int((u < 4) == (v < 4)) for u, v in cands]
    df_feat = build_features_df(
        cands, E_qe, E_txt, E_tfidf, phash, attrs, labels=labels,
        E_img_raw=E_img, E_txt_raw=E_txt, E_mm=E_mm, X_word=X_w, X_char=X_c, retrieval_ctx=ctx,
    )
    assert set(FEAT_COLS).issubset(df_feat.columns)
    assert (df_feat[df_feat["label"] == 0]["phi_storage"] == -1).all()

    sampled = sample_aa_hnm(df_feat, neg_pos_ratio=2, seed=42)
    assert "sample_weight" in sampled.columns
    dropped = apply_modality_dropout(sampled, p_drop_img=0.5, p_drop_txt=0.5, seed=42, mode="augment")
    assert len(dropped) > len(sampled)
    assert (dropped["is_img_missing"].sum() + dropped["is_txt_missing"].sum()) > 0

    p_fake = np.where(df_feat["label"].to_numpy() == 1, 0.85, 0.10).astype(np.float32)
    meta_df = build_graph_meta_features(df_feat, p_fake, n_nodes=8)
    assert "p_2hop_sq_cos" in meta_df.columns and "deg_min" in meta_df.columns
    m_meta = train_graph_meta_stacker(meta_df, df_feat["label"].to_numpy(), use_ensemble=False)
    p_meta = predict_graph_meta(m_meta, meta_df)
    assert p_meta.shape == (len(df_feat),)


def test_ablation_synthetic_smoke():
    with open(Path("configs/pipeline.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    res = run_ablation(cfg, synthetic=True)
    assert len(res) == 5
    assert list(res["config"]) == [
        "C0_baseline",
        "C1_plus_qe_tfidf",
        "C2_plus_rerank_attrs",
        "C3_plus_aahnm_dropout",
        "C4_full_pipeline",
    ]
    assert (res["rowwise_f1"] > 0.5).all()


def test_unseen_csv_dataset_build_and_search(tmp_path):
    deploy_dir = Path("models/productmatch_deploy_v3")
    if not (deploy_dir / "img_model_fold0.pt").exists():
        pytest.skip("Pretrained deploy artifacts not present")

    from PIL import Image
    from build_index import build_gallery_index
    from engine import ProductMatchEngine
    from models_def import parse_attributes_dict

    attrs = parse_attributes_dict("Samsung Galaxy A54 5G 128GB")
    assert attrs["storage"] == 128.0 and "5g" in attrs["tiers"] and "a54" in attrs["model_codes"]
    assert parse_attributes_dict("")["storage"] is None

    art_dir = tmp_path / "art"
    art_dir.mkdir()
    for fname in (
        "system_config.json",
        "lgb_reranker_best.txt",
        "cb_reranker_best.cbm",
        "tfidf_vectorizers.joblib",
        "img_model_fold0.pt",
        "txt_model_fold0.pt",
    ):
        if (deploy_dir / fname).exists():
            (art_dir / fname).symlink_to((deploy_dir / fname).resolve())

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    Image.new("RGB", (64, 64), color=(10, 120, 200)).save(img_dir / "ok.jpg")
    (img_dir / "corrupt.jpg").write_bytes(b"not-an-image")

    csv_path = tmp_path / "new_dataset.csv"
    pd.DataFrame([
        {"posting_id": "new_1", "title": "Apple iPhone 15 128GB Pro", "image": "ok.jpg"},
        {"posting_id": "new_2", "title": "Apple iPhone 15 256GB Pro", "image": "missing.jpg"},
        {"posting_id": "new_3", "title": "", "image": "corrupt.jpg"},
    ]).to_csv(csv_path, index=False)

    build_gallery_index(art_dir=str(art_dir), data_path=str(csv_path), img_dir=str(img_dir), fold=None)
    eng = ProductMatchEngine(art_dir=str(art_dir))
    res = eng.search(image=None, title="Apple iPhone 15 128GB Pro", top_k=5, tau=0.1)
    assert res["modalities"] == {"has_image": False, "has_text": True}
    assert any(m["posting_id"] == "new_1" for m in res["matches"])
    assert all(m["label_group"] is None for m in res["matches"])


def test_app_trust_boundary_and_corrupt_upload():
    deploy_dir = Path("models/productmatch_deploy_v3")
    if not (deploy_dir / "gallery.parquet").exists() or not (deploy_dir / "img_model_fold0.pt").exists():
        pytest.skip("Built gallery index and model weights not present")

    import asyncio
    import io
    from fastapi import HTTPException, UploadFile
    from starlette.requests import Request
    import app as web_app

    assert web_app._safe_image_path("../../etc/passwd") is None
    sample = web_app.get_random_sample()
    assert "posting_id" in sample

    req = Request({"type": "http", "method": "POST", "path": "/api/search", "headers": [], "client": ("127.0.0.1", 12345)})
    bad_file = UploadFile(filename="bad.jpg", file=io.BytesIO(b"corrupt-bytes"))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(web_app.search_product(req, title="", sample_image_name="", file=bad_file))
    assert exc.value.status_code == 400


def test_vietnamese_accent_robustness_and_batch_predict(tmp_path):
    a_stage0 = extract_attributes("Cáp sạc hộp 2 cái 1kg 128GB")
    a_stage0_no = extract_attributes("Cap sac hop 2 cai 1kg 128GB")
    assert a_stage0["weight"] == a_stage0_no["weight"] == 1000.0
    assert a_stage0["storage"] == 128.0

    deploy_dir = Path("models/productmatch_deploy_v3")
    if not (deploy_dir / "img_model_fold0.pt").exists():
        pytest.skip("Pretrained deploy artifacts not present")

    from PIL import Image
    from models_def import parse_attributes_dict
    from predict import predict_dataset

    a_vn = parse_attributes_dict("Đế sạc nhanh Anker 20W 10000mAh Chính Hãng")
    a_no = parse_attributes_dict("De sac nhanh Anker 20W 10000mAh Chinh Hang")
    assert a_vn == a_no

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    Image.new("RGB", (64, 64), color=(50, 90, 140)).save(img_dir / "a.jpg")
    csv_path = tmp_path / "batch.csv"
    out_csv = tmp_path / "sub.csv"
    pd.DataFrame([
        {"posting_id": "b1", "title": "Apple iPhone 15 128GB Pro chính hãng", "image": "a.jpg"},
        {"posting_id": "b2", "title": "Apple iPhone 15 128GB Pro chinh hang", "image": "a.jpg"},
        {"posting_id": "b3", "title": "Apple iPhone 15 256GB Pro chinh hang", "image": "missing.jpg"},
    ]).to_csv(csv_path, index=False)

    out_df = predict_dataset(str(csv_path), str(img_dir), str(deploy_dir), str(out_csv), top_k=3, tau=0.3)
    assert list(out_df.columns) == ["posting_id", "matches"]
    m_b1 = set(out_df.loc[out_df["posting_id"] == "b1", "matches"].iloc[0].split())
    assert "b1" in m_b1 and "b2" in m_b1 and "b3" not in m_b1
