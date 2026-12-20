# ProductMatch v3 — Unified Training, Benchmark & Full-Gallery Report
- **Image Backbone:** `google/siglip2-base-patch16-224` (`img_size=224`)
- **Text Backbone:** `intfloat/multilingual-e5-base` | **PriceRunner:** `True` | **OCR:** `False` | **K_top:** `50`
- **Ensemble CatBoost:** `True` | **Full Gallery Size:** `27,188`
- **Best tau (Fold 3):** `0.800` (`tau_soft=0.35`) | **Val F1:** `0.8629`

## 1. Shopee Holdout Fold 4
| Chế độ (Fold 4) | Row-wise F1 | Precision | Recall |
|---|---:|---:|---:|
| `clean` | 0.8369 | 0.8338 | 0.6316 |
| `no_img` | 0.7913 | 0.8167 | 0.5433 |
| `no_txt` | 0.6877 | 0.6877 | 0.4079 |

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

## 4. ABO Hardness Accuracy (C2)
| Hardness | Count | Accuracy |
|---|---:|---:|
| `random` | 1957 | 1.0000 |
| `same_listing` | 3906 | 0.9992 |
| `same_type` | 631 | 1.0000 |
| `same_type_same_brand` | 1318 | 0.9962 |

## 5. ProMaPen Test Conflict Separation
| Match Type | `num_conflict >= 1` |
|---|---:|
| `close_nonmatch` | 0.4574 |
| `match` | 0.1881 |
| `medium_nonmatch` | 0.4914 |
