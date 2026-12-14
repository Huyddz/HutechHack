import io
import os
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image

from engine import ProductMatchEngine

ART_DIR = "models/productmatch_deploy"
IMG_DIR = os.path.realpath("data/raw/multimodal-product-matching-challenge/train_images")

app = FastAPI(title="ProductMatch End-to-End System")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

engine = ProductMatchEngine(art_dir=ART_DIR)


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


@app.get("/images/{filename}")
def serve_image(filename: str):
    path = _safe_image_path(filename)
    if path:
        return FileResponse(path)
    raise HTTPException(status_code=404, detail="Image not found")


@app.get("/api/random-sample")
def get_random_sample():
    vc = engine.gallery_df["label_group"].value_counts()
    valid_groups = vc[vc >= 2].index
    sample = engine.gallery_df[engine.gallery_df["label_group"].isin(valid_groups)].sample(1).iloc[0]
    return {
        "posting_id": str(sample["posting_id"]),
        "title": str(sample["title"]),
        "image": str(sample["image"]),
        "label_group": int(sample["label_group"]),
        "group_size": int(vc[sample["label_group"]]),
    }


@app.post("/api/search")
async def search_product(
    title: Optional[str] = Form(""),
    sample_image_name: Optional[str] = Form(""),
    disable_image: bool = Form(False),
    disable_text: bool = Form(False),
    tau: Optional[float] = Form(None),
    file: Optional[UploadFile] = File(None),
):
    img = None
    if not disable_image:
        if file is not None and file.filename:
            content = await file.read()
            img = Image.open(io.BytesIO(content))
        elif sample_image_name:
            path = _safe_image_path(sample_image_name)
            if path:
                img = Image.open(path)

    query_title = "" if disable_text else (title or "")
    try:
        return engine.search(image=img, title=query_title, tau=tau)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
