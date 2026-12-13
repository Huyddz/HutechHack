import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def _make_model(backend: str, n_estimators: int, learning_rate: float, num_leaves: int, seed: int):
    if backend == "catboost":
        try:
            from catboost import CatBoostClassifier

            return "catboost", CatBoostClassifier(
                iterations=n_estimators,
                learning_rate=learning_rate,
                depth=6,
                random_seed=seed,
                verbose=False,
            )
        except ImportError:
            pass

    if backend in ("lightgbm", "catboost"):
        try:
            from lightgbm import LGBMClassifier

            return "lightgbm", LGBMClassifier(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                num_leaves=num_leaves,
                random_state=seed,
                verbose=-1,
            )
        except ImportError:
            pass

    # shortcut: sklearn fallback when lightgbm/catboost are unavailable locally
    from sklearn.ensemble import HistGradientBoostingClassifier

    return "sklearn", HistGradientBoostingClassifier(
        max_iter=min(n_estimators, 300),
        learning_rate=learning_rate,
        max_leaf_nodes=num_leaves,
        random_state=seed,
    )


def _fit_model(kind: str, model, train_df: pd.DataFrame, val_df: pd.DataFrame | None, feat_cols: list[str]):
    X_tr = train_df[feat_cols]
    y_tr = train_df["label"].to_numpy()
    w_tr = train_df["sample_weight"].to_numpy() if "sample_weight" in train_df.columns else None

    if kind == "lightgbm" and val_df is not None and len(val_df) > 0:
        import lightgbm as lgb

        model.fit(
            X_tr,
            y_tr,
            sample_weight=w_tr,
            eval_set=[(val_df[feat_cols], val_df["label"].to_numpy())],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
    elif kind == "catboost" and val_df is not None and len(val_df) > 0:
        model.fit(
            X_tr,
            y_tr,
            sample_weight=w_tr,
            eval_set=(val_df[feat_cols], val_df["label"].to_numpy()),
            early_stopping_rounds=50,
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
    if splits < 2:
        kind, m = _make_model(backend, n_estimators, learning_rate, num_leaves, seed)
        _fit_model(kind, m, train_df, None, feat_cols)
        return m.predict_proba(train_df[feat_cols])[:, 1].astype(np.float32)

    skf = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
    for tr_idx, va_idx in skf.split(train_df, y):
        kind, m = _make_model(backend, n_estimators, learning_rate, num_leaves, seed)
        _fit_model(kind, m, train_df.iloc[tr_idx], None, feat_cols)
        oof[va_idx] = m.predict_proba(train_df.iloc[va_idx][feat_cols])[:, 1]
    return oof


def train_iterative_reranker(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None,
    feat_cols: list[str],
    backend: str = "lightgbm",
    n_estimators: int = 1000,
    learning_rate: float = 0.05,
    num_leaves: int = 63,
    seed: int = 42,
    iterative_hard_mining: bool = True,
):
    """Train GBDT reranker with optional 2-round Iterative Hard Mining."""
    df_tr = train_df.copy()
    if "sample_weight" not in df_tr.columns:
        df_tr["sample_weight"] = 1.0

    if not iterative_hard_mining:
        kind, model_v1 = _make_model(backend, n_estimators, learning_rate, num_leaves, seed)
        return _fit_model(kind, model_v1, df_tr, val_df, feat_cols)

    oof_probs = _predict_oof(df_tr, feat_cols, backend, n_estimators, learning_rate, num_leaves, seed)
    hard_fp_mask = (df_tr["label"] == 0) & (oof_probs > 0.5)
    df_tr.loc[hard_fp_mask, "sample_weight"] *= 2.0

    kind, model_v2 = _make_model(backend, int(n_estimators * 1.2), learning_rate * 0.6, num_leaves, seed)
    return _fit_model(kind, model_v2, df_tr, val_df, feat_cols)
