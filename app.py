from collections import defaultdict, deque
import hmac
import io
import os
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from PIL import Image, UnidentifiedImageError

from engine import ProductMatchEngine
from predict import predict_dataset

ART_DIR = os.environ.get("PRODUCTMATCH_ART_DIR", "models/productmatch_deploy_v3")
IMG_DIR = os.path.realpath(os.environ.get("PRODUCTMATCH_IMG_DIR", "data/raw/multimodal-product-matching-challenge/train_images"))
_EXTRA_IMG_ROOTS = {
    "promapen": os.path.realpath("data/raw/dataset_huy/promapen"),
    "abo": os.path.realpath("data/processed/gallery_images/abo"),
    "ecommerce": os.path.realpath("data/raw/ECOMMERCE_PRODUCT_IMAGES"),
}
API_KEY = os.environ.get("PRODUCTMATCH_API_KEY", "").strip()
CORS_ORIGINS = [
    o.strip()
    for o in os.environ.get(
        "PRODUCTMATCH_CORS_ORIGINS",
        "http://127.0.0.1:8000,http://localhost:8000,https://productmatch-hutech.pages.dev,https://huyddz.github.io,https://productmatch-hutech.netlify.app,https://main--productmatch-hutech.netlify.app,null",
    ).split(",")
    if o.strip()
]

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_INGEST_IMAGE_BYTES = 5 * 1024 * 1024
MAX_BATCH_BYTES = 25 * 1024 * 1024


def _is_valid_image_magic(data: bytes) -> bool:
    return (
        data.startswith(b"\xff\xd8\xff")
        or data.startswith(b"\x89PNG\r\n\x1a\n")
        or data.startswith((b"GIF87a", b"GIF89a"))
        or (len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP")
    )


def _session_id_from_req(request: Request) -> str:
    raw = (request.headers.get("X-Session-ID") or "").strip()
    return "".join(c for c in raw if c.isalnum() or c in "-_")[:64]

app = FastAPI(title="ProductMatch Local Web Service")
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_origin_regex=r"^https://[a-z0-9-]+\.productmatch-hutech\.pages\.dev$",
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key", "X-Session-ID", "ngrok-skip-browser-warning"],
)

_rate_buckets: dict[str, deque[float]] = defaultdict(deque)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "same-origin"
    resp.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    return resp


def _check_rate_limit(request: Request, bucket: str, max_requests: int = 60, window_sec: float = 60.0):
    ip = request.client.host if request.client else "local"
    key = f"{bucket}:{ip}"
    now = time.monotonic()
    q = _rate_buckets[key]
    while q and now - q[0] > window_sec:
        q.popleft()
    if len(q) >= max_requests:
        raise HTTPException(status_code=429, detail="Quá nhiều yêu cầu. Vui lòng thử lại sau ít giây.")
    q.append(now)


def require_api_key(x_api_key: Optional[str] = Header(default=None)):
    if not API_KEY:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, API_KEY):
        raise HTTPException(status_code=401, detail="Thiếu hoặc sai X-API-Key.")


def _compute_public_dataset_summary() -> tuple[list[dict], int]:
    """Build sanitized, aggregated dataset metrics without exposing internal paths or filenames."""
    import pandas as pd

    processed_dir = Path("data/processed")
    raw_dir = Path("data/raw")
    summary: list[dict] = []
    total_images = 0

    def _parquet_len(name: str) -> int:
        p = processed_dir / name
        if not p.exists():
            return 0
        import pyarrow.parquet as pq

        return int(pq.read_metadata(p).num_rows)

    def _count_files(path: Path) -> int:
        if not path.exists():
            return 0
        return sum(1 for f in path.iterdir() if f.is_file() and not f.name.startswith("."))

    src_counts = engine.gallery_df["source"].fillna("shopee").value_counts().to_dict() if "source" in engine.gallery_df.columns else {"shopee": int(len(engine.gallery_df))}
    sh_train_imgs = _count_files(raw_dir / "multimodal-product-matching-challenge" / "train_images")
    sh_test_imgs = _count_files(raw_dir / "multimodal-product-matching-challenge" / "test_images")
    sh_imgs = sh_train_imgs + sh_test_imgs
    total_images += sh_imgs
    summary.append({
        "name": "Shopee Product Matching",
        "modality": "Ảnh + Văn bản",
        "records": f"{int(src_counts.get('shopee', 0)):,} Gallery / 27,188 Train",
        "images": sh_imgs,
    })

    pr_rows = _parquet_len("pricerunner_folds.parquet")
    if pr_rows:
        pr_gal = int(src_counts.get("pricerunner", 0))
        summary.append({
            "name": "PriceRunner",
            "modality": "Văn bản (SKU)",
            "records": f"{pr_gal:,} Gallery / {pr_rows:,} SP" if pr_gal else f"{pr_rows:,} sản phẩm",
            "images": 0,
        })

    abo_tr = _parquet_len("abo_train_pairs.parquet")
    abo_te = _parquet_len("abo_test_pairs.parquet")
    if abo_tr or abo_te:
        abo_gal = int(src_counts.get("abo", 0))
        summary.append({
            "name": "ABO-Matching (SigLIP2)",
            "modality": "Ảnh + Văn bản",
            "records": f"{abo_gal:,} Gallery / {abo_tr + abo_te:,} cặp" if abo_gal else f"{abo_tr + abo_te:,} cặp ({abo_tr:,} train / {abo_te:,} test)",
            "images": abo_gal,
        })

    pm_tr = _parquet_len("promapen_train_pairs.parquet")
    pm_te = _parquet_len("promapen_test_pairs.parquet")
    pm_imgs = _count_files(raw_dir / "dataset_huy" / "promapen" / "images" / "test")
    total_images += pm_imgs
    if pm_tr or pm_te:
        pm_gal = int(src_counts.get("promapen", 0))
        summary.append({
            "name": "ProMaPen",
            "modality": "Ảnh + Văn bản (Hard Neg)",
            "records": f"{pm_gal:,} Gallery / {pm_tr + pm_te:,} cặp" if pm_gal else f"{pm_tr + pm_te:,} cặp ({pm_tr:,} train / {pm_te:,} test)",
            "images": pm_imgs,
        })

    epi_rows = _parquet_len("ecommerce_images_manifest.parquet")
    total_images += epi_rows
    if epi_rows:
        epi_gal = int(src_counts.get("ecommerce", 0))
        summary.append({
            "name": "Ecommerce Product Images",
            "modality": "Ảnh (9 ngành hàng)",
            "records": f"{epi_gal:,} Gallery / {epi_rows:,} ảnh" if epi_gal else f"{epi_rows:,} ảnh phân loại",
            "images": epi_rows,
        })

    return summary, int(total_images)


def _ensure_cloud_artifacts(art_dir: str):
    """Download and extract model bundle once when running on a stateless cloud host."""
    bundle_url = os.environ.get("PRODUCTMATCH_BUNDLE_URL", "").strip()
    marker = Path(art_dir) / "img_model_fold0.pt"
    if not bundle_url or marker.exists():
        return
    if not bundle_url.startswith("https://"):
        raise ValueError("PRODUCTMATCH_BUNDLE_URL must use https://")
    Path(art_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        urllib.request.urlretrieve(bundle_url, tmp_path)
        with zipfile.ZipFile(tmp_path, "r") as zf:
            # Guard against zip-slip path traversal
            root = Path(art_dir).resolve()
            for member in zf.infolist():
                target = (root / member.filename).resolve()
                if not str(target).startswith(str(root) + os.sep):
                    raise ValueError(f"Unsafe zip member: {member.filename}")
            zf.extractall(art_dir)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


_ensure_cloud_artifacts(ART_DIR)
_REQUIRED_ARTIFACTS_OK = all(
    os.path.isfile(os.path.join(ART_DIR, fn))
    for fn in ("gallery_img_emb.npy", "gallery_txt_emb.npy", "img_model_fold0.pt", "txt_model_fold0.pt")
)
if _REQUIRED_ARTIFACTS_OK:
    engine = ProductMatchEngine(art_dir=ART_DIR)
else:
    engine = ProductMatchEngine.create_lightweight(art_dir=ART_DIR)
_PUBLIC_DATASETS, _TOTAL_IMAGES = _compute_public_dataset_summary()


def _safe_image_path(filename: str) -> str | None:
    if not filename:
        return None
    if "/" in filename:
        prefix, _, rel = filename.partition("/")
        root = _EXTRA_IMG_ROOTS.get(prefix)
        if not root or not rel or ".." in rel.split("/"):
            return None
        target = os.path.realpath(os.path.join(root, rel))
        return target if (target.startswith(root + os.sep) and os.path.isfile(target)) else None
    target = os.path.realpath(os.path.join(IMG_DIR, os.path.basename(filename)))
    if target.startswith(IMG_DIR + os.sep) and os.path.isfile(target):
        return target
    return None


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/health")
def health():
    return {"status": "ok", "local_only": True, "gallery_size": int(len(engine.gallery_df))}


@app.get("/images/{filename:path}")
def serve_image(filename: str):
    path = _safe_image_path(filename)
    if path:
        return FileResponse(path, headers={"Cache-Control": "public, max-age=86400"})
    raise HTTPException(status_code=404, detail="Image not found")


@app.get("/api/random-sample")
def get_random_sample():
    if len(engine.gallery_df) == 0:
        raise HTTPException(status_code=404, detail="Gallery is empty.")
    gdf = engine.gallery_df
    if "has_img" in gdf.columns and "has_txt" in gdf.columns:
        demo_df = gdf[gdf["has_img"].fillna(False) & gdf["has_txt"].fillna(False)]
        if len(demo_df) > 0:
            gdf = demo_df
    if "label_group" in gdf.columns:
        vc = gdf["label_group"].dropna().value_counts()
        valid_groups = vc[vc >= 2].index
        if len(valid_groups) > 0:
            sample = gdf[gdf["label_group"].isin(valid_groups)].sample(1).iloc[0]
            grp = sample["label_group"]
            return {
                "posting_id": str(sample["posting_id"]),
                "source": str(sample["source"]) if "source" in sample and sample["source"] else "shopee",
                "title": str(sample["title"]),
                "image": str(sample["image"]),
                "label_group": int(grp) if isinstance(grp, (int, np.integer, float)) else str(grp),
                "group_size": int(vc[grp]),
            }
    sample = gdf.sample(1).iloc[0]
    return {
        "posting_id": str(sample["posting_id"]),
        "title": str(sample["title"]),
        "image": str(sample["image"]),
        "label_group": None,
        "group_size": 1,
    }


@app.get("/api/status")
def get_status():
    img_name = str(engine.cfg.get("img_model_name", "")).lower()
    img_label = "SigLIP2-Base" if "siglip2" in img_name else ("SigLIP" if "siglip" in img_name else "ConvNeXt-Small")
    opt_active = bool(getattr(engine, "opt_cfg", None) and getattr(engine, "opt_models", None))
    reranker_label = (
        "LightGBM + CatBoost 81-feat (3-fold)"
        if opt_active
        else ("LightGBM + CatBoost (adaptive)" if engine.cb_reranker is not None else "LightGBM")
    )
    k_top = engine.cfg.get("k_top", 30)
    return {
        "gallery_size": int(len(engine.gallery_df)),
        "source_counts": {str(k): int(v) for k, v in engine.gallery_df["source"].fillna("shopee").value_counts().items()} if "source" in engine.gallery_df.columns else {"shopee": int(len(engine.gallery_df))},
        "total_images": _TOTAL_IMAGES,
        "total_datasets": len(_PUBLIC_DATASETS),
        "device": engine.device.upper(),
        "best_tau": engine.cfg.get("best_tau"),
        "tau_by_mode": engine.cfg.get("tau_by_mode"),
        "val_f1_clean": engine.opt_cfg.get("val_rowwise_f1") if opt_active else engine.cfg.get("val_f1_clean"),
        "emb_dim": engine.cfg.get("emb_dim"),
        "img_size": engine.cfg.get("img_size"),
        "feature_count": len(engine.opt_cfg.get("stage3_feature_cols", [])) if opt_active else len(engine.cfg.get("feature_cols", [])),
        "security_mode": "Protected" if API_KEY else "Public Demo",
        "auth_required": bool(API_KEY),
        "must_not_link_count": len(getattr(engine, "must_not_link", ())),
        "shadow_count": len(getattr(engine, "_shadow_items", ())),
        "snapshot_version": getattr(engine, "shadow_version", 0),
        "wal_seq_id": getattr(engine, "last_seq_id", 0),
        "attr_schema_version": "2.0",
        "tfidf_scale_note": "normalized [0,1]" if getattr(engine, "has_separate_tfidf", False) else "legacy Word+Char sum (may exceed 1.0)",
        "architecture": {
            "image_backbone": img_label,
            "text_backbone": "Multilingual-E5-Base",
            "reranker": reranker_label,
            "retrieval": f"FAISS + TF-IDF + pHash (K={k_top})",
        },
        "datasets": _PUBLIC_DATASETS,
    }


@app.post("/api/batch-predict", dependencies=[Depends(require_api_key)])
async def batch_predict(
    request: Request,
    file: UploadFile = File(...),
    tau: Optional[float] = Form(None),
):
    _check_rate_limit(request, "batch", max_requests=10, window_sec=60.0)
    ext = Path(file.filename or "").suffix.lower()
    if ext not in (".csv", ".parquet"):
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ tệp .csv hoặc .parquet.")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Tệp tải lên đang trống.")
    if len(content) > MAX_BATCH_BYTES:
        raise HTTPException(status_code=413, detail="Tệp vượt quá giới hạn 25 MB.")
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, f"input{ext}")
        out_path = os.path.join(tmpdir, "submission.csv")
        with open(in_path, "wb") as f:
            f.write(content)
        try:
            predict_dataset(in_path, IMG_DIR, ART_DIR, out_path, tau=tau)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Không thể xử lý tệp dữ liệu: {e}")
        with open(out_path, "rb") as f:
            csv_bytes = f.read()
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="submission.csv"'},
    )


@app.post("/api/ingest", dependencies=[Depends(require_api_key)])
async def ingest_product(
    request: Request,
    title: Optional[str] = Form(""),
    posting_id: Optional[str] = Form(""),
    brand: Optional[str] = Form(""),
    promote_global: bool = Form(False),
    file: Optional[UploadFile] = File(None),
):
    """Add a brand-new SKU to the isolated session Hot Tier (or global shadow store when promoted)."""
    _check_rate_limit(request, "ingest", max_requests=10, window_sec=60.0)
    import hashlib as _hashlib

    img, img_sha = None, ""
    if file is not None and file.filename:
        content = await file.read()
        if len(content) > MAX_INGEST_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="Ảnh Hot Tier vượt quá giới hạn 5 MB.")
        if not _is_valid_image_magic(content):
            raise HTTPException(status_code=400, detail="Định dạng ảnh không hợp lệ (chỉ hỗ trợ JPEG/PNG/WEBP/GIF).")
        img_sha = _hashlib.sha256(content).hexdigest()
        try:
            img = Image.open(io.BytesIO(content))
            img.load()
        except (UnidentifiedImageError, OSError) as e:
            raise HTTPException(status_code=400, detail=f"Invalid or corrupted image file: {e}")
    sid = _session_id_from_req(request)
    try:
        return engine.ingest_item(
            image=img, title=title or "", posting_id=posting_id or "", brand=brand or "",
            session_id=sid, promote_global=promote_global, image_sha256=img_sha,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/feedback", dependencies=[Depends(require_api_key)])
def submit_feedback(
    request: Request,
    query_id: str = Form(...),
    candidate_id: str = Form(...),
    decision: str = Form(...),
    reason: str = Form(""),
):
    _check_rate_limit(request, "feedback", max_requests=120, window_sec=60.0)
    try:
        rec = engine.record_feedback(query_id, candidate_id, decision, reason)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"ok": True, "record": rec, "must_not_link_count": len(engine.must_not_link)}


@app.get("/api/qa/lookup/{posting_id}", dependencies=[Depends(require_api_key)])
def qa_lookup(posting_id: str):
    """Diagnostic lookup confirming whether a target posting_id exists in the loaded gallery."""
    df = engine.gallery_df
    hits = df[df["posting_id"].astype(str) == str(posting_id)]
    if len(hits) == 0:
        return {"found": False, "posting_id": posting_id, "gallery_size": int(len(df))}
    r = hits.iloc[0]
    return {
        "found": True,
        "posting_id": str(r["posting_id"]),
        "source": str(r["source"]) if "source" in r else "shopee",
        "title": str(r["title"]),
        "has_img": bool(r["has_img"]) if "has_img" in r else False,
        "has_txt": bool(r["has_txt"]) if "has_txt" in r else True,
        "product_type": str(r["product_type"]) if "product_type" in r else "",
        "brands": str(r["brands"]) if "brands" in r else "",
        "gallery_size": int(len(df)),
    }


@app.post("/api/search", dependencies=[Depends(require_api_key)])
async def search_product(
    request: Request,
    title: Optional[str] = Form(""),
    sample_image_name: Optional[str] = Form(""),
    disable_image: bool = Form(False),
    disable_text: bool = Form(False),
    tau: Optional[float] = Form(None),
    query_id: Optional[str] = Form(""),
    debug: bool = Form(False),
    file: Optional[UploadFile] = File(None),
):
    _check_rate_limit(request, "search", max_requests=60, window_sec=60.0)
    if not getattr(engine, "artifacts_loaded", True):
        raise HTTPException(
            status_code=503,
            detail="Gallery embeddings / model weights are not loaded on this host. Set PRODUCTMATCH_ART_DIR or PRODUCTMATCH_BUNDLE_URL.",
        )
    img = None
    if not disable_image:
        if file is not None and file.filename:
            content = await file.read()
            if len(content) > MAX_IMAGE_BYTES:
                raise HTTPException(status_code=413, detail="Ảnh vượt quá giới hạn 10 MB.")
            try:
                img = Image.open(io.BytesIO(content))
                img.load()
            except (UnidentifiedImageError, OSError) as e:
                raise HTTPException(status_code=400, detail=f"Invalid or corrupted image file: {e}")
        elif sample_image_name:
            path = _safe_image_path(sample_image_name)
            if path:
                try:
                    img = Image.open(path)
                    img.load()
                except (UnidentifiedImageError, OSError) as e:
                    raise HTTPException(status_code=400, detail=f"Invalid or corrupted image file: {e}")

    query_title = "" if disable_text else (title or "")
    sid = _session_id_from_req(request)
    t0 = time.perf_counter()
    try:
        out = engine.search(image=img, title=query_title, tau=tau, query_id=query_id or "", debug=debug, session_id=sid)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    out["latency_ms"] = latency_ms
    return out
