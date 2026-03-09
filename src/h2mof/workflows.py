"""Shared workflow helpers for split intersection and train->infer cycles."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .cli_utils import intersect_split
from .methods.registry import REGISTRY
from .paths import method_outdir


def collect_split_intersections(
    *,
    split_paths: Mapping[str, Path],
    methods: Sequence[str],
    df_labels: pd.DataFrame,
    target_col: str,
    target_key: str,
    logger=None,
) -> dict[str, list[str]]:
    """Collect per-split common IDs across methods for one target."""

    intersections: dict[str, list[str]] = {}
    for split_name, split_json in split_paths.items():
        ids, _ = intersect_split(
            split_json=split_json,
            split_name=split_name,
            methods=methods,
            df_labels=df_labels,
            target_col=target_col,
            target_key=target_key,
            logger=logger,
        )
        intersections[str(split_name)] = ids
    return intersections


def run_method_cycle(
    *,
    method: str,
    target_key: str,
    target_col: str,
    seed: int,
    epochs: int,
    df_labels: pd.DataFrame | None,
    train_ids: list[str],
    val_ids: list[str],
    eval_ids: list[str],
    outdir: Path | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Train then infer a registry method via direct registry dispatch."""

    if method not in REGISTRY:
        raise ValueError(f"Unknown method: {method}. Available methods: {list(REGISTRY)}")

    spec = REGISTRY[method]
    resolved_outdir = outdir or method_outdir(method, target_key)
    resolved_outdir.mkdir(parents=True, exist_ok=True)

    spec.train(
        outdir=resolved_outdir,
        train_ids=train_ids,
        val_ids=val_ids,
        target_col=target_col,
        seed=int(seed),
        epochs=int(epochs),
        df_labels=df_labels,
    )
    ids, y_true, y_pred = spec.infer(
        outdir=resolved_outdir,
        test_ids=list(eval_ids),
        target_col=target_col,
        df_labels=df_labels,
    )
    return ids, y_true, y_pred
