# ProductMatch

Hệ thống **Đối sánh Sản phẩm Đa phương thức Có Nhận thức Thuộc tính** (*Attribute-Aware Multimodal Entity Resolution*), kết hợp biểu diễn sâu (**SigLIP2-Base** + **multilingual-e5-base**, không gian 512-d ArcFace), truy xuất đa kênh (**FAISS** + **TF-IDF** + **pHash**, `K=50`), xếp hạng lại bằng **LightGBM + CatBoost ensemble** có ràng buộc thuộc tính 3 trạng thái dạng tập hợp và hậu xử lý đồ thị chống sáp nhập nhầm (`tau_soft = 0.35`).

## Khởi chạy nhanh (1 bước)

Không cần thao tác CLI phức tạp, chỉ cần chạy:

```bash
./start.sh
```

Script tự động chọn môi trường `productmatch`, khởi động máy chủ FastAPI tại `http://127.0.0.1:8000` và mở trình duyệt.

Nếu dùng Docker:

```bash
docker build -t productmatch .
docker run --rm -p 8000:8000 productmatch
```

## Chức năng trên giao diện Web

1. **Đối sánh sản phẩm:** Kéo thả ảnh và/hoặc nhập tiêu đề (hoặc chọn mẫu ngẫu nhiên từ Gallery). Hỗ trợ công tắc giả lập thiếu ảnh/thiếu text, thanh trượt chỉnh ngưỡng $\tau$ trực tiếp, hiển thị thuộc tính trích xuất chuẩn hóa (`GB`, `g`, `ml`, `pack`, `tiers`, `model_codes`), danh sách **Trùng khớp** và **Ứng viên bị loại** do mâu thuẫn thuộc tính.
2. **Xử lý hàng loạt:** Tải lên tệp `.csv` hoặc `.parquet` ngay trên trình duyệt để chạy toàn bộ pipeline 5 tầng và tự động tải về `submission.csv` (`posting_id,matches`).
3. **Hệ thống & Dữ liệu:** Theo dõi trạng thái **Unified Gallery** (`84.605` SP từ 4 nguồn: `PriceRunner 35.311`, `Shopee 27.188`, `ABO 19.912`, `ProMaPen 2.194`), cấu hình mặc định **v3 hiệu chỉnh (`K=80`) + nhánh truy vấn ngắn (`≤ 3` từ)** + hook Cross-Encoder tùy chọn (`PRODUCTMATCH_CROSS_ENCODER`).

## So sánh thông số các phiên bản

| Phiên bản | Image Backbone | Gallery | `K_top` | Reranker | `tau` (Fold 3) | Val F1 (Fold 3) | Fold 4 `clean` (F1 / P / R) | Fold 4 `no_img` (F1 / P / R) | Fold 4 `no_txt` F1 |
|---|---|---:|---:|---|---:|---:|---|---|---:|
| v1 | `convnext_small` (`256px`) | 5.424 | 30 | LightGBM | 0.740 | **0.8837** | — | — | — |
| v2 | `convnext_small` (`256px`) | 5.424 | 30 | LightGBM | 0.530 | 0.8660 | **0.8577** (0.8490 / 0.6872) | 0.7998 (0.8271 / 0.5994) | 0.7907 |
| v3 gốc | `siglip2-base-patch16-224` (`224px`) | 27.188 | 50 | LGB 0.6 + CB 0.4 | 0.800 (`tau_soft=0.35`) | 0.8629 | 0.8369 (0.8338 / 0.6316) | 0.7913 (0.8167 / 0.5433) | 0.6877 |
| **v3 hiệu chỉnh (Live)** | `siglip2-base-patch16-224` (`224px`) | **84.605** *(4 nguồn)* | **80** | Adaptive LGB + CB (`21` feats) + short-query branch | `0.75` / `0.60` (`no_img`) | **0.8652** (`0.8231` `no_img`) | 0.8558 (0.8834 / 0.6407) | **0.8169** (0.8255 / 0.6449) | 0.6889 |
| v4 short-query *(lưu riêng)* | `siglip2-base-patch16-224` (`224px`) | 27.188 | 50 | Adaptive LGB + CB (`28` feats) | `0.90` / `0.80` / `0.90` | 0.7978 (`0.7980` / `0.7591`) | 0.8155 (0.8360 / 0.5444) | 0.7761 (0.6635 / 0.5928) | **0.8024** (P 0.8235 / R 0.5099) |

### Kiểm định hiệu suất **v4 short-query** (Kaggle + Live CPU)

- **Short-query holdout (`1.858` cặp, `short_query_eval_pairs.parquet`):** `PR-AUC = 0.9748`, `ROC-AUC = 0.9036`, **`Precision = 0.9883`**, `Recall = 0.4505`, `F1 = 0.6189` (ngưỡng `0.80` ưu tiên Precision rất cao).
- **Cải thiện nổi bật:** `no_txt` tăng **`+0.1135` F1** (`0.6889 → 0.8024`, vượt cả v2 ConvNeXt `0.7907`).
- **Top 5 đặc trưng LightGBM (theo gain):** `q_token_coverage` (`3.81M`), `s_txt` (`1.50M`), `num_conflict` (`0.81M`), `s_img` (`0.50M`), `s_tfidf_char` (`0.31M`).
- **Độ trễ & kiểm thử live (CPU, `27.188` SP):**
  - `"smart watch"` (`312.9 ms` cold) → toàn bộ match là `smartwatch` (`0.9379–0.9506`), **0** điện thoại lọt vào.
  - `"Smartwacth M4"` (`133.1 ms`) → `train_3814562139` đạt **`0.9869`** (tăng từ `0.8738` ở v3).
  - `"Little Palmerhaus Tottori Baby Towel"` (`120.7 ms`) → `0.9712`, `0.9257`.
  - `"power bank 10000mah"` (`112.8 ms`) → 3 match đúng `10000mAh` (`0.9409–0.9445`), chặn đúng xung đột thương hiệu/thông số (`REJECTED_CONFLICT`).
- **Đánh đổi cần lưu ý:** `v4` hiện chỉ index `27.188` SP Shopee (chưa gộp `PriceRunner`/`ABO`/`ProMaPen` như v3 `84.605`), và ngưỡng `0.90`/`0.80` đang siết Recall ở Fold 4 `clean`/`no_img` (so với v3 hiệu chỉnh). Trong suy luận CPU, `s_txt_pretrained` tái dùng `s_txt` để tránh nạp thêm 1 model E5 gốc `1.1 GB`.

> **Bundle v3 (Hugging Face, `1.98 GB`):** `https://huggingface.co/HuyPalmer/product_match_hutech_hack_2026/resolve/main/productmatch_deploy_v3.zip` (chỉ tải về khi chạy server stateless qua biến `PRODUCTMATCH_BUNDLE_URL`).

## Thông số kỹ thuật & Cải tiến huấn luyện

- **Biểu diễn đa phương thức (OOF 5-fold, `StratifiedGroupKFold`):**
  - Image Encoder: `google/siglip2-base-patch16-224` (`224×224`, chuẩn hóa `[0.5, 0.5, 0.5]`, `512-d` L2-norm); `Sub-center ArcFace` (`K=3`, `s=30.0`, `m=0.4`).
  - Text Encoder: `intfloat/multilingual-e5-base` (tăng cường thêm `PriceRunner` giàu SKU) + `Word/Char-wb TF-IDF` (`50.000` chiều).
  - Pipeline Kaggle hợp nhất 1 lượt chạy ([train_v3_full_gallery.py](kaggle/train_v3_full_gallery.py)), đồng bộ toàn bộ vector về không gian `fold0`.
- **Chuẩn hóa dữ liệu (`processed_v2`, `SHA-256: 30/30 OK`):**
  - Giải mã sạch `284` chuỗi bytes literal `b"..."` của Shopee (`decode_bytes_literal()`), vá `104` dòng mojibake `ProMaPen` (còn `0` lỗi ở `title_clean`).
  - `normalize_search_text()` chuẩn hóa khoảng trắng/typo (`Smartwacth` → `smartwatch`, `power bank` → `powerbank`, `blutooth` → `bluetooth`, `chager` → `charger`, `hedset` → `headset`).
  - Trích thuộc tính **dạng tập hợp** (`storage_all`, `weight_all`, `volume_all`, `pack_all`, `compare_num_sets`, dung sai `2%`) và vá lỗi regex bắt nhầm `4g`/`5g` thành gram.
  - Rebuild `gallery_tfidf.npz` `(84605, 50000)` và re-encode **`406` dòng** lỗi/typo/mojibake bằng `E5-Base`, dựng lại `gallery_txt.faiss`.
  - Gắn `category` (`66.189/84.605`) và `brand` (`44.601/84.605`), giữ `hard_filter_allowed=false` (không lọc cứng `mobile_phone` vs `smartphone`).
- **Truy xuất, Reranker & Hậu xử lý đồ thị:**
  - Truy xuất: `α-Query Expansion` (`k=3`, `α=3.0`, `τ_qe=0.75`), `K_top=50`, `FAISS IndexFlatIP`, sparse `TF-IDF`, và **vectorized `pHash` (`uint64` popcount, `Hamming ≤ 4`)**.
  - Reranker (`21` đặc trưng): `AA-HNM` (`40%` conflict hard, `40%` semantic hard, `20%` easy, `weight = 1 + 1.5*conflict`), `Modality Dropout` (`15%`/`15%`), IHM 2 vòng.
  - **Adaptive Ensemble & Ngưỡng (không train lại, tối ưu trên Fold 3):** `clean` (`0.4 LGB + 0.6 CB`, `tau=0.75`), `no_img` (`1.0 CB`, `tau=0.60`), `no_txt` (`0.6 LGB + 0.4 CB`, `tau=0.80`), fallback nút cô lập `tau_soft=0.35`, cắt cạnh yếu nhất giữa cặp mâu thuẫn. Hỗ trợ cờ `has_img`/`has_txt` theo từng dòng gallery.
- **Benchmark ngoài miền:**
  - **ABO-Matching (`7.812` cặp test, SigLIP2 768-d):** `C0` cosine F1 `0.8395` → `C2` (`AA-HNM + Dropout + IHM`) F1 `0.9990` (`no_img`: `0.9974`, `no_txt`: `0.6877`). *Lưu ý: cặp dương thuộc cùng listing nên dễ phân tách.*
  - **ProMaPen (`311` cặp test):** tỷ lệ gắn cờ `num_conflict >= 1`: `close_nonmatch: 0.4574`, `medium_nonmatch: 0.4914`, `match: 0.1881`.
- **Triển khai tự động:** Cloudflare Worker KV pointer (`productmatch-url-pointer.productmatch-huy.workers.dev`) + `com.productmatch.tunnel-sync` (ngoài `~/Documents/`, tự restart `cloudflared` nếu tunnel chết) + `com.productmatch.keepawake` (`caffeinate -s`) → không tốn build credits Netlify khi restart máy. Backup cục bộ mới nhất: `data/artifacts/gallery_all.zip` (`740.6 MB`).

## Kiến trúc 5 tầng

```text
├── configs/pipeline.yaml        # Cấu hình siêu tham số & đường dẫn
├── data/
│   ├── raw/                     # Dữ liệu gốc (Shopee, dataset_huy: PriceRunner & ProMaPen)
│   ├── processed/               # Parquet chuẩn hóa phục vụ huấn luyện tăng cường
│   └── artifacts/               # Artifacts trung gian (.npy, .faiss, .parquet)
├── models/productmatch_deploy_v4/ # Trọng số v4 (SigLIP2+E5 Hybrid, LGB+CB 28 feats, dual TF-IDF)
├── kaggle/train_v4_short_query.py # Script hợp nhất v4 (InfoNCE + Short-Crop + Diff-LR)
├── kaggle/train_v3_full_gallery.py # Script hợp nhất v3 trên Kaggle GPU
├── src/
│   ├── stage0_data/             # StratifiedGroupKFold, chuẩn hóa thuộc tính, noise, metrics
│   ├── stage1_encoders/         # Sub-center ArcFace, SigLIP2/ConvNeXt, E5, Word+Char TF-IDF
│   ├── stage2_retrieval/        # α-Query Expansion, FAISS + pHash multi-channel union
│   ├── stage3_rerank/           # Tri-state attrs, neighborhood feats, AA-HNM, dropout, GBDT
│   └── stage4_graph/            # Reciprocal averaging & Conflict-Aware edge pruning
├── models_def.py                # Kiến trúc ShopeeImageNet/ShopeeTextNet & parser thuộc tính
├── build_index.py               # Đồng bộ Gallery FAISS về không gian vector fold0
├── prepare_datasets.py          # Chuẩn hóa PriceRunner + ProMaPen + Shopee
├── predict.py                   # Suy luận hàng loạt -> submission.csv
├── engine.py                    # Lõi suy luận end-to-end
├── app.py & index.html          # FastAPI backend & Web UI
├── start.sh                     # Khởi chạy 1 bước
├── Dockerfile                   # Đóng gói container
└── run_ablation.py              # Thực nghiệm đối chứng 5 cấu hình
```

## Dữ liệu đã chuẩn hóa sẵn (`data/processed/`)

| Tệp | Quy mô | Mục đích |
|---|---|---|
| `pricerunner_folds.parquet` | 35.311 dòng (13.233 nhóm) | Tăng cường văn bản giàu mã SKU/điện máy |
| `combined_text_train.parquet` | 62.499 dòng (22.044 nhóm) | Gộp Shopee + PriceRunner (5 fold không rò rỉ) |
| `promapen_train_pairs.parquet` | 1.244 cặp | Cặp âm khó (`close_nonmatch`) cho reranker |
| `promapen_test_pairs.parquet` | 311 cặp (309 đủ 2 ảnh cục bộ) | Đánh giá ngoài miền (out-of-domain) |

## Lệnh nâng cao (khi cần)

```bash
conda activate productmatch
pytest tests/test_pipeline.py             # Chạy bộ kiểm thử (10 tests, tránh file v2 cũ trong data/raw/)
python prepare_datasets.py                 # Tái tạo dữ liệu chuẩn hóa
python build_index.py --fold -1            # Dựng lại Gallery Index trên dữ liệu mới
python build_all_gallery.py                # Gộp đủ 5 dataset (102.868 SP trên Kaggle GPU -> gallery_all.zip)
python run_ablation.py --synthetic         # Chạy thực nghiệm đối chứng nhanh
```

Có thể đổi thư mục model hoặc ảnh khi chạy web bằng biến môi trường `PRODUCTMATCH_ART_DIR` và `PRODUCTMATCH_IMG_DIR`.
