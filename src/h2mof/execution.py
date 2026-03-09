"""Shared execution helpers for ID availability and registry-based inference."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from .paths import PC_DIR, VOXEL_DIR

_METHOD_ASSET_DEFAULTS: dict[str, tuple[Path, str]] = {
    "voxels": (VOXEL_DIR, ".npy"),
    "pointclouds": (PC_DIR, ".npy"),
}


def filter_labeled_ids(df: pd.DataFrame, ids: Iterable[str], target_col: str) -> list[str]:
    """Keep IDs that exist in ``df`` and have a non-null value for ``target_col``."""

    return [mid for mid in ids if (mid in df.index and pd.notnull(df.loc[mid, target_col]))]


def available_ids_for_method(
    *,
    method: str,
    ids: Iterable[str],
    df_labels: pd.DataFrame,
    target_col: str,
    asset_overrides: dict[str, Path | None] | None = None,
    fallback_to_default_assets: bool = True,
) -> list[str]:
    """Return candidate IDs usable by one method after label and asset checks."""

    candidates = filter_labeled_ids(df_labels, ids, target_col)
    asset_defaults = _METHOD_ASSET_DEFAULTS.get(method)
    if asset_defaults is None:
        return candidates

    default_dir, suffix = asset_defaults
    if asset_overrides is not None and method in asset_overrides:
        asset_dir = asset_overrides[method]
    elif fallback_to_default_assets:
        asset_dir = default_dir
    else:
        asset_dir = None

    if asset_dir is None:
        return []

    root = Path(asset_dir)
    return [mid for mid in candidates if (root / f"{mid}{suffix}").exists()]


def available_ids_by_method(
    *,
    methods: Sequence[str],
    ids: Iterable[str],
    df_labels: pd.DataFrame,
    target_col: str,
    asset_overrides: dict[str, Path | None] | None = None,
    fallback_to_default_assets: bool = True,
) -> tuple[dict[str, list[str]], list[str]]:
    """Return per-method available IDs and their intersection."""

    availability = {
        method: available_ids_for_method(
            method=method,
            ids=ids,
            df_labels=df_labels,
            target_col=target_col,
            asset_overrides=asset_overrides,
            fallback_to_default_assets=fallback_to_default_assets,
        )
        for method in methods
    }
    intersection = (
        set.intersection(*(set(method_ids) for method_ids in availability.values()))
        if availability
        else set()
    )
    return availability, sorted(intersection)


def run_method_inference(
    *,
    method: str,
    outdir: Path,
    test_ids: Sequence[str],
    target_col: str,
    df_labels: pd.DataFrame | None,
    voxel_dir_override: str | Path | None = None,
    pc_dir_override: str | Path | None = None,
) -> tuple[list[str], Any, Any]:
    """Dispatch inference through the central method registry."""

    from .methods.registry import REGISTRY

    if method not in REGISTRY:
        raise ValueError(f"Unknown method: {method}. Available methods: {list(REGISTRY)}")

    infer_kwargs: dict[str, Any] = {}
    if method == "voxels":
        infer_kwargs["voxel_dir_override"] = (
            str(voxel_dir_override) if voxel_dir_override is not None else None
        )
    elif method == "pointclouds":
        infer_kwargs["pc_dir_override"] = (
            str(pc_dir_override) if pc_dir_override is not None else None
        )

    spec = REGISTRY[method]
    return spec.infer(
        outdir=outdir,
        test_ids=list(test_ids),
        target_col=target_col,
        df_labels=df_labels,
        **infer_kwargs,
    )
