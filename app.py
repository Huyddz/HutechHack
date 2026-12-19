from collections import defaultdict, deque
import hmac
import io
import os
import tempfile
import time
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from PIL import Image, UnidentifiedImageError

from db import LocalProductDB
from engine import ProductMatchEngine
from predict import predict_dataset

ART_DIR = os.environ.get("PRODUCTMATCH_ART_DIR", "models/productmatch_deploy")
IMG_DIR = os.path.realpath(os.environ.get("PRODUCTMATCH_IMG_DIR", "data/raw/multimodal-product-matching-challenge/train_images"))
DB_PATH = os.environ.get("PRODUCTMATCH_DB_PATH", "data/processed/productmatch.db")
EXTRA_PARQUET = os.environ.get("PRODUCTMATCH_EXTRA_PARQUET", "data/processed/pricerunner_folds.parquet")
API_KEY = os.environ.get("PRODUCTMATCH_API_KEY", "").strip()
CORS_ORIGINS = [
    o.strip()
    for o in os.environ.get(
        "PRODUCTMATCH_CORS_ORIGINS",
        "http://127.0.0.1:8000,http://localhost:8000,https://productmatch-hutech.netlify.app,https://main--productmatch-hutech.netlify.app,null",
    ).split(",")
    if o.strip()
]

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_BATCH_BYTES = 25 * 1024 * 1024

app = FastAPI(title="ProductMatch Local Web Service")
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key", "ngrok-skip-browser-warning"],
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


engine = ProductMatchEngine(art_dir=ART_DIR)
db = LocalProductDB(db_path=DB_PATH)
db.sync_gallery(engine.gallery_df, extra_parquet=EXTRA_PARQUET)


def _safe_image_path(filename: str) -> str | None:
    if not filename:
        return None
    target = os.path.realpath(os.path.join(IMG_DIR, os.path.basename(filename)))
    if target.startswith(IMG_DIR + os.sep) and os.path.exists(target):
        return target
    return None


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/health")
def health():
    return {"status": "ok", "local_only": True, "gallery_size": int(len(engine.gallery_df))}


@app.get("/images/{filename}")
def serve_image(filename: str):
    path = _safe_image_path(filename)
    if path:
        return FileResponse(path)
    raise HTTPException(status_code=404, detail="Image not found")


@app.get("/api/random-sample")
def get_random_sample():
    if len(engine.gallery_df) == 0:
        raise HTTPException(status_code=404, detail="Gallery is empty.")
    if "label_group" in engine.gallery_df.columns:
        vc = engine.gallery_df["label_group"].dropna().value_counts()
        valid_groups = vc[vc >= 2].index
        if len(valid_groups) > 0:
            sample = engine.gallery_df[engine.gallery_df["label_group"].isin(valid_groups)].sample(1).iloc[0]
            grp = sample["label_group"]
            return {
                "posting_id": str(sample["posting_id"]),
                "title": str(sample["title"]),
                "image": str(sample["image"]),
                "label_group": int(grp) if isinstance(grp, (int, np.integer, float)) else str(grp),
                "group_size": int(vc[grp]),
            }
    sample = engine.gallery_df.sample(1).iloc[0]
    return {
        "posting_id": str(sample["posting_id"]),
        "title": str(sample["title"]),
        "image": str(sample["image"]),
        "label_group": None,
        "group_size": 1,
    }


@app.get("/api/status")
def get_status():
    processed_dir = Path("data/processed")
    raw_dir = Path("data/raw")
    processed_files = [
        {"name": p.name, "size_mb": round(p.stat().st_size / (1024 * 1024), 2)}
        for p in sorted(processed_dir.glob("*.parquet"))
    ] if processed_dir.exists() else []
    raw_entries = [
        p.name for p in sorted(raw_dir.iterdir())
        if p.is_dir() and not p.name.startswith(".")
    ] if raw_dir.exists() else []
    return {
        "gallery_size": int(len(engine.gallery_df)),
        "device": engine.device,
        "best_tau": engine.cfg.get("best_tau"),
        "val_f1_clean": engine.cfg.get("val_f1_clean"),
        "img_model_name": engine.cfg.get("img_model_name"),
        "txt_model_name": engine.cfg.get("txt_model_name"),
        "emb_dim": engine.cfg.get("emb_dim"),
        "img_size": engine.cfg.get("img_size"),
        "art_dir": ART_DIR,
        "img_dir": IMG_DIR,
        "auth_enabled": bool(API_KEY),
        "db_stats": db.stats(),
        "processed_files": processed_files,
        "raw_datasets": raw_entries,
    }


@app.get("/api/catalog-search", dependencies=[Depends(require_api_key)])
def catalog_search(
    q: str = Query(..., min_length=2, max_length=200),
    limit: int = Query(10, ge=1, le=50),
    source: Optional[str] = Query(None),
):
    return {"query": q, "results": db.search_fts(q, limit=limit, source=source)}


@app.get("/api/history", dependencies=[Depends(require_api_key)])
def query_history(limit: int = Query(20, ge=1, le=100)):
    return {"items": db.get_history(limit=limit)}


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


@app.post("/api/search", dependencies=[Depends(require_api_key)])
async def search_product(
    request: Request,
    title: Optional[str] = Form(""),
    sample_image_name: Optional[str] = Form(""),
    disable_image: bool = Form(False),
    disable_text: bool = Form(False),
    tau: Optional[float] = Form(None),
    file: Optional[UploadFile] = File(None),
):
    _check_rate_limit(request, "search", max_requests=60, window_sec=60.0)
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
    t0 = time.perf_counter()
    try:
        out = engine.search(image=img, title=query_title, tau=tau)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    out["latency_ms"] = latency_ms

    # Augment with local SQLite FTS5 keyword/SKU hits across Gallery + extra catalog
    db_hits = db.search_fts(query_title, limit=6) if query_title.strip() else []
    seen_ids = {m["posting_id"] for m in out["matches"]}
    out["db_related"] = [h for h in db_hits if h["posting_id"] not in seen_ids][:6]

    db.log_query(
        title=query_title,
        has_image=out["modalities"]["has_image"],
        has_text=out["modalities"]["has_text"],
        tau_used=out["tau_used"],
        match_count=len(out["matches"]),
        reject_count=len(out["rejected_hard_negatives"]),
        latency_ms=latency_ms,
        top_match_id=out["matches"][0]["posting_id"] if out["matches"] else None,
    )
    return out
