# ProductMatch — Báo cáo Kiểm thử Tổng hợp (Kaggle-ready)

## 1. Chỉ số Shopee (Mô hình triển khai `models/productmatch_deploy`)
- **Validation F1 (clean):** `0.8837` tại ngưỡng `tau = 0.74`
- **Backbones:** `convnext_small.fb_in22k_ft_in1k` + `intfloat/multilingual-e5-base` (`emb_dim = 512`)

## 2. Benchmark Thực nghiệm ABO-Matching (`32,188` cặp train / `7,812` cặp test, SigLIP2 768-d)
| Cấu hình | Precision | Recall | F1 | ROC-AUC | PR-AUC | Best tau |
|---|---:|---:|---:|---:|---:|---:|
| `C0_siglip2_avg_cosine` | 0.7463 | 0.9593 | 0.8395 | 0.9138 | 0.8886 | 0.740 |
| `C1_lgbm_attrs_standard` | 0.9977 | 1.0000 | 0.9988 | 1.0000 | 1.0000 | 0.300 |
| `C2_lgbm_aahnm_dropout_ihm` | 0.9987 | 0.9992 | 0.9990 | 1.0000 | 1.0000 | 0.520 |

## 3. Độ bền khi thiếu phương thức trên ABO Test (`C1` vs `C2` có Modality Dropout)
| Kịch bản | C1 F1 | C1 ROC-AUC | C2 F1 | C2 ROC-AUC |
|---|---:|---:|---:|---:|
| `clean` | 0.9988 | 1.0000 | 0.9990 | 1.0000 |
| `no_img` | 0.0000 | 0.9996 | 0.9974 | 0.9997 |
| `no_txt` | 0.0000 | 0.5000 | 0.6877 | 0.8154 |

## 4. Độ chính xác theo độ khó cặp trên ABO Test (`C2`)
| Hardness | Số cặp | Accuracy |
|---|---:|---:|
| `random` | 1957 | 1.0000 |
| `same_listing` | 3906 | 0.9992 |
| `same_type` | 631 | 1.0000 |
| `same_type_same_brand` | 1318 | 0.9962 |

## 5. Tỷ lệ bắt mâu thuẫn thuộc tính trên ProMaPen Test (`311` cặp ngoài miền)
| Match Type | Tỷ lệ `num_conflict >= 1` |
|---|---:|
| `close_nonmatch` | 0.4574 |
| `match` | 0.1881 |
| `medium_nonmatch` | 0.4914 |

## 6. Kiểm kê bộ dữ liệu chuẩn hóa (`data/processed/`)
| Tệp Parquet | Số dòng | Số cột |
|---|---:|---:|
| `abo_test_pairs.parquet` | 7,812 | 22 |
| `abo_train_pairs.parquet` | 32,188 | 22 |
| `combined_text_train.parquet` | 62,499 | 15 |
| `ecommerce_images_manifest.parquet` | 18,175 | 3 |
| `pricerunner_folds.parquet` | 35,311 | 15 |
| `promapen_test_pairs.parquet` | 311 | 24 |
| `promapen_train_pairs.parquet` | 1,244 | 24 |
