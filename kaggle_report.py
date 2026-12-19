import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from src.stage3_rerank.aa_hnm import sample_aa_hnm
from src.stage3_rerank.gbdt_trainer import train_iterative_reranker
from src.stage3_rerank.modality_dropout import apply_modality_dropout

ABO_FEATS = [
    "s_img",
    "s_txt",
    "s_prod",
    "s_diff",
    "phi_storage",
    "phi_weight",
    "phi_volume",
    "phi_pack",
    "code_jacc",
    "tier_conflict",
    "code_conflict",
    "num_match",
    "num_conflict",
    "is_img_missing",
    "is_txt_missing",
]


def _best_tau_and_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict:
    best_tau, best_f1 = 0.5, -1.0
    for tau in np.linspace(0.20, 0.90, 71):
        pred = (scores >= tau).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_tau = float(f1), float(tau)
    pred_best = (scores >= best_tau).astype(int)
    return {
        "precision": round(float(precision_score(y_true, pred_best, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred_best, zero_division=0)), 4),
        "f1": round(float(best_f1), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "best_tau": round(best_tau, 3),
    }


def _apply_eval_dropout(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    out = df.copy()
    if mode == "no_img":
        out.loc[:, ["s_img", "s_prod", "s_diff"]] = np.nan
        out.loc[:, "is_img_missing"] = 1
    elif mode == "no_txt":
        out.loc[:, ["s_txt", "s_prod", "s_diff"]] = np.nan
        out.loc[:, "is_txt_missing"] = 1
    return out


def run_benchmark() -> dict:
    abo_tr = pd.read_parquet("data/processed/abo_train_pairs.parquet")
    abo_te = pd.read_parquet("data/processed/abo_test_pairs.parquet")
    y_te = abo_te["label"].to_numpy()

    # Reserve 20% of train as internal val for threshold/early stopping (never touch test for tuning)
    rng = np.random.default_rng(42)
    is_val = rng.random(len(abo_tr)) < 0.2
    tr_sub = abo_tr[~is_val].reset_index(drop=True)
    va_sub = abo_tr[is_val].reset_index(drop=True)
    y_va = va_sub["label"].to_numpy()

    results = {}

    # 1. Baseline: avg cosine (image + text)
    va_base = (0.5 * (va_sub["s_img"] + va_sub["s_txt"])).to_numpy()
    te_base = (0.5 * (abo_te["s_img"] + abo_te["s_txt"])).to_numpy()
    t0 = _best_tau_and_metrics(y_va, va_base)["best_tau"]
    pred0 = (te_base >= t0).astype(int)
    results["C0_siglip2_avg_cosine"] = {
        "precision": round(float(precision_score(y_te, pred0, zero_division=0)), 4),
        "recall": round(float(recall_score(y_te, pred0, zero_division=0)), 4),
        "f1": round(float(f1_score(y_te, pred0, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_te, te_base)), 4),
        "pr_auc": round(float(average_precision_score(y_te, te_base)), 4),
        "best_tau": t0,
    }

    # 2. LightGBM standard reranker (uniform pairs, no AA-HNM, no dropout)
    m_std = train_iterative_reranker(
        tr_sub, va_sub, ABO_FEATS, backend="lightgbm",
        n_estimators=500, learning_rate=0.05, num_leaves=31, seed=42, iterative_hard_mining=False,
    )
    t_std = _best_tau_and_metrics(y_va, m_std.predict_proba(va_sub[ABO_FEATS])[:, 1])["best_tau"]
    sc_std = m_std.predict_proba(abo_te[ABO_FEATS])[:, 1]
    p_std = (sc_std >= t_std).astype(int)
    results["C1_lgbm_attrs_standard"] = {
        "precision": round(float(precision_score(y_te, p_std, zero_division=0)), 4),
        "recall": round(float(recall_score(y_te, p_std, zero_division=0)), 4),
        "f1": round(float(f1_score(y_te, p_std, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_te, sc_std)), 4),
        "pr_auc": round(float(average_precision_score(y_te, sc_std)), 4),
        "best_tau": t_std,
    }

    # 3. LightGBM + AA-HNM + Modality Dropout + 2-round Iterative Hard Mining
    tr_adv = sample_aa_hnm(tr_sub, lam=0.5, neg_pos_ratio=5, beta=1.5, seed=42)
    tr_adv = apply_modality_dropout(tr_adv, p_drop_img=0.15, p_drop_txt=0.15, seed=42)
    m_adv = train_iterative_reranker(
        tr_adv, va_sub, ABO_FEATS, backend="lightgbm",
        n_estimators=500, learning_rate=0.05, num_leaves=31, seed=42, iterative_hard_mining=True,
    )
    t_adv = _best_tau_and_metrics(y_va, m_adv.predict_proba(va_sub[ABO_FEATS])[:, 1])["best_tau"]
    sc_adv = m_adv.predict_proba(abo_te[ABO_FEATS])[:, 1]
    p_adv = (sc_adv >= t_adv).astype(int)
    results["C2_lgbm_aahnm_dropout_ihm"] = {
        "precision": round(float(precision_score(y_te, p_adv, zero_division=0)), 4),
        "recall": round(float(recall_score(y_te, p_adv, zero_division=0)), 4),
        "f1": round(float(f1_score(y_te, p_adv, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_te, sc_adv)), 4),
        "pr_auc": round(float(average_precision_score(y_te, sc_adv)), 4),
        "best_tau": t_adv,
    }

    # Robustness under missing modalities on ABO test set (comparing C1 vs C2)
    robustness = {}
    for mode in ("clean", "no_img", "no_txt"):
        te_m = _apply_eval_dropout(abo_te, mode)
        for label, mdl, tau in (("C1_standard", m_std, t_std), ("C2_aahnm_dropout", m_adv, t_adv)):
            sc = mdl.predict_proba(te_m[ABO_FEATS])[:, 1]
            pred = (sc >= tau).astype(int)
            robustness[f"{mode}__{label}"] = {
                "f1": round(float(f1_score(y_te, pred, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_te, sc)), 4),
            }

    # Hardness slice accuracy on C2
    hardness_breakdown = {}
    for h in sorted(abo_te["hardness"].unique()):
        mask = (abo_te["hardness"] == h).to_numpy()
        hardness_breakdown[h] = {
            "count": int(mask.sum()),
            "acc": round(float((p_adv[mask] == y_te[mask]).mean()), 4),
        }

    # Dataset inventory
    inventory = {}
    for p in sorted(Path("data/processed").glob("*.parquet")):
        df_i = pd.read_parquet(p)
        inventory[p.name] = {"rows": int(len(df_i)), "cols": int(df_i.shape[1])}

    with open("models/productmatch_deploy/system_config.json", "r", encoding="utf-8") as f:
        shopee_cfg = json.load(f)

    pm_te = pd.read_parquet("data/processed/promapen_test_pairs.parquet")
    promapen_conflict_rate = {
        mt: round(float((grp["num_conflict"] >= 1).mean()), 4)
        for mt, grp in pm_te.groupby("match_type")
    }

    report = {
        "shopee_deploy_val": {
            "val_f1_clean": shopee_cfg["val_f1_clean"],
            "best_tau": shopee_cfg["best_tau"],
            "img_model": shopee_cfg["img_model_name"],
            "txt_model": shopee_cfg["txt_model_name"],
            "emb_dim": shopee_cfg["emb_dim"],
        },
        "abo_test_benchmark": results,
        "abo_robustness_dropout": robustness,
        "abo_hardness_accuracy_C2": hardness_breakdown,
        "promapen_test_conflict_rate": promapen_conflict_rate,
        "processed_inventory": inventory,
    }

    out_dir = Path("reports")
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "kaggle_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    md_lines = [
        "# ProductMatch — Báo cáo Kiểm thử Tổng hợp (Kaggle-ready)",
        "",
        "## 1. Chỉ số Shopee (Mô hình triển khai `models/productmatch_deploy`)",
        f"- **Validation F1 (clean):** `{shopee_cfg['val_f1_clean']}` tại ngưỡng `tau = {shopee_cfg['best_tau']}`",
        f"- **Backbones:** `{shopee_cfg['img_model_name']}` + `{shopee_cfg['txt_model_name']}` (`emb_dim = {shopee_cfg['emb_dim']}`)",
        "",
        "## 2. Benchmark Thực nghiệm ABO-Matching (`32,188` cặp train / `7,812` cặp test, SigLIP2 768-d)",
        "| Cấu hình | Precision | Recall | F1 | ROC-AUC | PR-AUC | Best tau |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, m in results.items():
        md_lines.append(f"| `{k}` | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['best_tau']:.3f} |")

    md_lines += [
        "",
        "## 3. Độ bền khi thiếu phương thức trên ABO Test (`C1` vs `C2` có Modality Dropout)",
        "| Kịch bản | C1 F1 | C1 ROC-AUC | C2 F1 | C2 ROC-AUC |",
        "|---|---:|---:|---:|---:|",
    ]
    for mode in ("clean", "no_img", "no_txt"):
        c1 = robustness[f"{mode}__C1_standard"]
        c2 = robustness[f"{mode}__C2_aahnm_dropout"]
        md_lines.append(f"| `{mode}` | {c1['f1']:.4f} | {c1['roc_auc']:.4f} | {c2['f1']:.4f} | {c2['roc_auc']:.4f} |")

    md_lines += [
        "",
        "## 4. Độ chính xác theo độ khó cặp trên ABO Test (`C2`)",
        "| Hardness | Số cặp | Accuracy |",
        "|---|---:|---:|",
    ]
    for h, st in hardness_breakdown.items():
        md_lines.append(f"| `{h}` | {st['count']} | {st['acc']:.4f} |")

    md_lines += [
        "",
        "## 5. Tỷ lệ bắt mâu thuẫn thuộc tính trên ProMaPen Test (`311` cặp ngoài miền)",
        "| Match Type | Tỷ lệ `num_conflict >= 1` |",
        "|---|---:|",
    ]
    for mt, rate in promapen_conflict_rate.items():
        md_lines.append(f"| `{mt}` | {rate:.4f} |")

    md_lines += [
        "",
        "## 6. Kiểm kê bộ dữ liệu chuẩn hóa (`data/processed/`)",
        "| Tệp Parquet | Số dòng | Số cột |",
        "|---|---:|---:|",
    ]
    for name, info in inventory.items():
        md_lines.append(f"| `{name}` | {info['rows']:,} | {info['cols']} |")

    (out_dir / "kaggle_benchmark_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines))
    return report


if __name__ == "__main__":
    run_benchmark()
