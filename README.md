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
3. **Hệ thống & Dữ liệu:** Theo dõi trạng thái **Unified Gallery** (`84.605` SP từ 4 nguồn: PriceRunner `35.311`, Shopee `27.188`, ABO `19.912`, ProMaPen `2.194`), cấu hình mô hình đang nạp (`val_f1_clean = 0.8652`, `tau = 0.75` clean / `0.60` text-only), thiết bị suy luận và danh sách bộ dữ liệu sẵn sàng.

## So sánh thông số các phiên bản

| Phiên bản | Image Backbone | Gallery | `K_top` | Reranker | `tau` (Fold 3) | Val F1 (Fold 3) | Fold 4 `clean` (F1 / P / R) | Fold 4 `no_img` F1 | Fold 4 `no_txt` F1 |
|---|---|---:|---:|---|---:|---:|---|---:|---:|
| v1 | `convnext_small` (`256px`) | 5.424 | 30 | LightGBM | 0.740 | **0.8837** | — | — | — |
| v2 | `convnext_small` (`256px`) | 5.424 | 30 | LightGBM | 0.530 | 0.8660 | **0.8577** (0.8490 / 0.6872) | 0.7998 | **0.7907** |
| v3 gốc | `siglip2-base-patch16-224` (`224px`) | **27.188** | **50** | LGB 0.6 + CB 0.4 | 0.800 (`tau_soft=0.35`) | 0.8629 | 0.8369 (0.8338 / 0.6316) | 0.7913 | 0.6877 |
| **v3 hiệu chỉnh (Live)** | `siglip2-base-patch16-224` (`224px`) | **84.605** *(4 nguồn)* | **50** | **Adaptive LGB + CB** | `0.75` / `0.60` (`no_img`) | **0.8652** (`0.8231` `no_img`) | **0.8558** (0.8834 / 0.6407) | **0.8169** (P 0.8255 / R 0.6449) | *(chưa đổi)* |

> **Bundle v3 (Hugging Face, `1.98 GB`):** `https://huggingface.co/HuyPalmer/product_match_hutech_hack_2026/resolve/main/productmatch_deploy_v3.zip` (chỉ tải về khi chạy server stateless qua biến `PRODUCTMATCH_BUNDLE_URL`).

## Kiến trúc 5 tầng

```text
├── configs/pipeline.yaml        # Cấu hình siêu tham số & đường dẫn
├── data/
│   ├── raw/                     # Dữ liệu gốc (Shopee, dataset_huy: PriceRunner & ProMaPen)
│   ├── processed/               # Parquet chuẩn hóa phục vụ huấn luyện tăng cường
│   └── artifacts/               # Artifacts trung gian (.npy, .faiss, .parquet)
├── models/productmatch_deploy_v3/ # Trọng số fold0 (SigLIP2+E5), LGB+CB, TF-IDF & Unified Gallery (84.605 SP)
├── kaggle/train_v3_full_gallery.py # Script hợp nhất 1 lượt chạy trên Kaggle GPU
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
pytest -v                                  # Chạy bộ kiểm thử (10 tests)
python prepare_datasets.py                 # Tái tạo dữ liệu chuẩn hóa
python build_index.py --fold -1            # Dựng lại Gallery Index trên dữ liệu mới
python build_all_gallery.py                # Gộp đủ 5 dataset (102.868 SP trên Kaggle GPU -> gallery_all.zip)
python run_ablation.py --synthetic         # Chạy thực nghiệm đối chứng nhanh
```

Có thể đổi thư mục model hoặc ảnh khi chạy web bằng biến môi trường `PRODUCTMATCH_ART_DIR` và `PRODUCTMATCH_IMG_DIR`.
