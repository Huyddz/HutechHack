# ProductMatch v2 — Báo cáo Huấn luyện & Kiểm thử Kaggle
- **Image Backbone:** `convnext_small.fb_in22k_ft_in1k` (`img_size=256`)
- **Text Backbone:** `intfloat/multilingual-e5-base` (extra PriceRunner: `True`)
- **Best tau (Fold 3):** `0.530` | **Val F1 (clean):** `0.8660`

## 1. Shopee Holdout Fold 4
| Chế độ kiểm thử | Row-wise F1 | Precision | Recall |
|---|---:|---:|---:|
| `clean` | 0.8577 | 0.8490 | 0.6872 |
| `no_img` | 0.7998 | 0.8271 | 0.5994 |
| `no_txt` | 0.7907 | 0.8992 | 0.5143 |

## 2. ABO-Matching Test (SigLIP2 768-d)
| Cấu hình | P | R | F1 | ROC-AUC | PR-AUC | tau |
|---|---:|---:|---:|---:|---:|---:|
| `C0_siglip2_avg_cosine` | 0.7463 | 0.9593 | 0.8395 | 0.9138 | 0.8886 | 0.740 |
| `C1_lgbm_attrs_standard` | 0.9977 | 1.0000 | 0.9988 | 1.0000 | 1.0000 | 0.300 |
| `C2_lgbm_aahnm_dropout_ihm` | 0.9987 | 0.9992 | 0.9990 | 1.0000 | 1.0000 | 0.520 |

## 3. ABO Robustness (C1 vs C2)
| Kịch bản | C1 F1 | C1 AUC | C2 F1 | C2 AUC |
|---|---:|---:|---:|---:|
| `clean` | 0.9988 | 1.0000 | 0.9990 | 1.0000 |
| `no_img` | 0.0000 | 0.9996 | 0.9974 | 0.9997 |
| `no_txt` | 0.0000 | 0.5000 | 0.6877 | 0.8154 |

## 4. ProMaPen Test Conflict Separation
| Match Type | `num_conflict >= 1` |
|---|---:|
| `close_nonmatch` | 0.4574 |
| `match` | 0.1881 |
| `medium_nonmatch` | 0.4914 |
