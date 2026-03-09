"""Random-forest baseline training and inference helpers."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, KFold

from h2mof.data import FEATURES
from h2mof.logging import get_logger

logger = get_logger("methods.rf")


def _train_rf(features: Any, targets: Any, seed: int) -> RandomForestRegressor:
    """Grid-search tuned RF baseline returning the best estimator."""

    param_grid = {
        "n_estimators": [200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5, 10],
        "max_features": [None, "sqrt"],
        "min_samples_leaf": [1, 2, 4],
    }

    base = RandomForestRegressor(random_state=seed, n_jobs=1)
    cv_splits = KFold(n_splits=3, shuffle=True, random_state=seed)
    grid = GridSearchCV(
        estimator=base,
        param_grid=param_grid,
        cv=cv_splits,
        scoring="r2",
        n_jobs=max(1, joblib.cpu_count() // 2),
        verbose=0,
        refit=True,
    )
    grid.fit(features, targets)
    return grid.best_estimator_


def train_with_splits(
    outdir: Path,
    train_ids: Sequence[str],
    val_ids: Sequence[str],
    target_col: str,
    seed: int,
    epochs: int,
    df_labels: pd.DataFrame | None,
) -> Path:
    """Train the RF baseline and save it under ``outdir``."""
    if df_labels is None:
        raise ValueError("df_labels must be provided for RF training.")
    df = df_labels
    X_tr = df.loc[train_ids, FEATURES]
    y_tr = df.loc[train_ids, target_col]
    logger.info(
        "Starting random-forest training: target=%s seed=%d train=%d validation=%d.",
        target_col,
        seed,
        len(train_ids),
        len(val_ids),
    )
    model = _train_rf(X_tr, y_tr, seed=seed)
    outdir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, outdir / "model.joblib")
    logger.info("Finished random-forest training: model=%s.", outdir / "model.joblib")
    return outdir


def infer_from_dir(
    outdir: Path,
    test_ids: Iterable[str],
    target_col: str,
    df_labels: pd.DataFrame | None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Run RF inference from ``outdir`` and return ``(ids, y_true, y_pred)``."""
    if df_labels is None:
        raise ValueError("df_labels must be provided for RF inference.")
    df = df_labels
    ids = list(test_ids)
    logger.info("Starting random-forest inference: target=%s samples=%d.", target_col, len(ids))
    test_df = df.loc[ids]
    X_te = test_df[FEATURES].astype(float)
    y_true = test_df[target_col].to_numpy(dtype=float)
    model = joblib.load(outdir / "model.joblib")
    y_pred = np.asarray(model.predict(X_te), dtype=float)
    logger.info("Finished random-forest inference: predictions=%d.", len(ids))
    return ids, y_true, y_pred
