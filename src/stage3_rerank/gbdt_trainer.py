import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class EnsembleReranker:
    """Logit-blended multi-family GBDT reranker (LightGBM + CatBoost + XGBoost)."""

    def __init__(self, models: list, weights: list[float] | None = None):
        self.models = models
        w = np.ones(len(models), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
        self.weights = w / w.sum()

    def predict_proba(self, X) -> np.ndarray:
        X_arr = X.to_numpy(dtype=np.float32) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float32)
        logits = np.zeros(len(X_arr), dtype=np.float64)
        for m, w in zip(self.models, self.weights):
            p = m.predict_proba(X_arr)[:, 1]
            logits += w * _logit(p)
        p1 = _sigmoid(logits).astype(np.float32)
        return np.column_stack([1.0 - p1, p1])


def _make_model(backend: str, n_estimators: int, learning_rate: float, num_leaves: int, seed: int):
    if backend == "xgboost":
        try:
            import xgboost as xgb

            return "xgboost", xgb.XGBClassifier(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=6,
                min_child_weight=20,
                subsample=0.8,
                colsample_bytree=0.75,
                reg_alpha=1.0,
                reg_lambda=2.0,
                tree_method="hist",
                eval_metric="logloss",
                random_state=seed,
                n_jobs=-1,
            )
        except ImportError:
            pass

    if backend == "catboost":
        try:
            from catboost import CatBoostClassifier

            return "catboost", CatBoostClassifier(
                iterations=n_estimators,
                learning_rate=max(learning_rate, 0.04),
                depth=6,
                l2_leaf_reg=4.0,
                random_seed=seed,
                thread_count=-1,
                allow_writing_files=False,
                verbose=False,
            )
        except ImportError:
            pass

    if backend in ("lightgbm", "catboost", "xgboost"):
        try:
            from lightgbm import LGBMClassifier

            return "lightgbm", LGBMClassifier(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                num_leaves=num_leaves,
                min_child_samples=40,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.75,
                reg_alpha=1.0,
                reg_lambda=2.0,
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            )
        except ImportError:
            pass

    from sklearn.ensemble import HistGradientBoostingClassifier

    return "sklearn", HistGradientBoostingClassifier(
        max_iter=min(n_estimators, 300),
        learning_rate=learning_rate,
        max_leaf_nodes=num_leaves,
        random_state=seed,
    )


def _fit_model(kind: str, model, train_df: pd.DataFrame, val_df: pd.DataFrame | None, feat_cols: list[str]):
    X_tr = train_df[feat_cols].to_numpy(dtype=np.float32)
    y_tr = train_df["label"].to_numpy()
    w_tr = train_df["sample_weight"].to_numpy(dtype=np.float32) if "sample_weight" in train_df.columns else None

    has_val = val_df is not None and len(val_df) > 0
    if has_val:
        X_va = val_df[feat_cols].to_numpy(dtype=np.float32)
        y_va = val_df["label"].to_numpy()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "lightgbm" and has_val:
            import lightgbm as lgb

            model.fit(
                X_tr,
                y_tr,
                sample_weight=w_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
        elif kind == "catboost" and has_val:
            model.fit(
                X_tr,
                y_tr,
                sample_weight=w_tr,
                eval_set=(X_va, y_va),
                early_stopping_rounds=50,
                verbose=False,
            )
        elif kind == "xgboost" and has_val:
            model.set_params(early_stopping_rounds=50)
            model.fit(
                X_tr,
                y_tr,
                sample_weight=w_tr,
                eval_set=[(X_va, y_va)],
                verbose=False,
            )
        else:
            model.fit(X_tr, y_tr, sample_weight=w_tr)
    return model


def _predict_oof(
    train_df: pd.DataFrame,
    feat_cols: list[str],
    backend: str,
    n_estimators: int,
    learning_rate: float,
    num_leaves: int,
    seed: int,
    n_splits: int = 3,
) -> np.ndarray:
    oof = np.zeros(len(train_df), dtype=np.float32)
    y = train_df["label"].to_numpy()
    min_cls = int(min((y == 0).sum(), (y == 1).sum()))
    splits = min(n_splits, min_cls)
    base_backend = "lightgbm" if backend == "ensemble" else backend

    if splits < 2:
        kind, m = _make_model(base_backend, n_estimators, learning_rate, num_leaves, seed)
        _fit_model(kind, m, train_df, None, feat_cols)
        return m.predict_proba(train_df[feat_cols].to_numpy(dtype=np.float32))[:, 1].astype(np.float32)

    if "u" in train_df.columns and train_df["u"].nunique() >= splits:
        splitter = GroupKFold(n_splits=splits).split(train_df, y, groups=train_df["u"].to_numpy())
    else:
        splitter = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed).split(train_df, y)

    for tr_idx, va_idx in splitter:
        kind, m = _make_model(base_backend, n_estimators, learning_rate, num_leaves, seed)
        _fit_model(kind, m, train_df.iloc[tr_idx], None, feat_cols)
        oof[va_idx] = m.predict_proba(train_df.iloc[va_idx][feat_cols].to_numpy(dtype=np.float32))[:, 1]
    return oof


def train_iterative_reranker(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None,
    feat_cols: list[str],
    backend: str = "lightgbm",
    n_estimators: int = 1200,
    learning_rate: float = 0.04,
    num_leaves: int = 63,
    seed: int = 42,
    iterative_hard_mining: bool = True,
):
    """Train GBDT reranker (single or LightGBM+CatBoost+XGBoost ensemble) with GroupKFold-safe IHM."""
    df_tr = train_df.copy()
    if "sample_weight" not in df_tr.columns:
        df_tr["sample_weight"] = np.float32(1.0)

    if iterative_hard_mining:
        oof_probs = _predict_oof(df_tr, feat_cols, backend, min(n_estimators, 400), learning_rate, num_leaves, seed)
        hard_fp_mask = (df_tr["label"].to_numpy() == 0) & (oof_probs > 0.5)
        df_tr.loc[hard_fp_mask, "sample_weight"] = np.minimum(
            df_tr.loc[hard_fp_mask, "sample_weight"] * 1.5, 3.0
        )

    if backend == "ensemble":
        models = []
        for b in ("lightgbm", "catboost", "xgboost"):
            kind, m = _make_model(b, n_estimators, learning_rate, num_leaves, seed)
            _fit_model(kind, m, df_tr, val_df, feat_cols)
            models.append(m)
        return EnsembleReranker(models)

    kind, model = _make_model(backend, n_estimators, learning_rate, num_leaves, seed)
    return _fit_model(kind, model, df_tr, val_df, feat_cols)
