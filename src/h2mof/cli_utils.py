"""CLI helpers for H2MOF."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from h2mof.constants import DEFAULT_POINTNET_EPOCHS, DEFAULT_VOXEL_EPOCHS
from h2mof.data import intersect_available_ids
from h2mof.methods.registry import REGISTRY
from h2mof.targets import TARGET_ORDER, target_label


def add_common_args(parser: argparse.ArgumentParser) -> None:
    """Register common CLI arguments shared by multiple subcommands."""
    parser.add_argument(
        "--targets",
        type=str,
        nargs="+",
        default=list(TARGET_ORDER),
        choices=list(TARGET_ORDER),
    )
    parser.add_argument("--seed", type=int, default=42)


def add_dl_epoch_args(parser: argparse.ArgumentParser) -> None:
    """Attach standard epoch overrides for deep-learning based methods."""
    parser.add_argument("--epochs-voxels", type=int, default=DEFAULT_VOXEL_EPOCHS)
    parser.add_argument("--epochs-pointclouds", type=int, default=DEFAULT_POINTNET_EPOCHS)


def add_method_toggles(parser: argparse.ArgumentParser) -> None:
    """Register boolean flags for each method in the central registry."""
    for key in REGISTRY:
        parser.add_argument(f"--{key}", action="store_true")


def selected_methods(args: argparse.Namespace) -> list[str]:
    """Return the method keys enabled via CLI toggles."""

    enabled: list[str] = [key for key in REGISTRY if getattr(args, key, False)]
    return enabled or list(REGISTRY)


def resolve_epoch_overrides(args: argparse.Namespace, methods: Sequence[str]) -> dict[str, int]:
    """Return epochs per method using CLI overrides with RF fixed at zero."""

    defaults = {
        "rf": 0,
        "voxels": int(getattr(args, "epochs_voxels", DEFAULT_VOXEL_EPOCHS)),
        "pointclouds": int(getattr(args, "epochs_pointclouds", DEFAULT_POINTNET_EPOCHS)),
    }
    return {m: int(defaults.get(m, 0)) for m in methods}


def log_split_intersection(
    logger: logging.Logger,
    *,
    split_name: str,
    target_key: str,
    methods: Sequence[str],
    avail_by_method: dict[str, list[str]],
    intersection_ids: Sequence[str],
) -> None:
    """Log per-method availability and the shared ID intersection for a split."""

    inter_n = len(intersection_ids)
    label = target_label(target_key)
    logger.info("Common %s IDs @ %s: %d", split_name, label, inter_n)

    for method in methods:
        available = len(avail_by_method.get(method, []))
        dropped = available - inter_n
        if dropped:
            logger.warning(
                "Method %s drops %d %s IDs due to missing assets/labels.",
                method,
                dropped,
                split_name,
            )

    if inter_n == 0:
        logger.warning(
            "Empty intersection for %s at %s. Check labels and method-specific assets.",
            split_name,
            label,
        )


def intersect_split(
    *,
    split_json: Path,
    split_name: str,
    methods: Sequence[str],
    df_labels: pd.DataFrame,
    target_col: str,
    target_key: str,
    logger: logging.Logger | None = None,
) -> tuple[list[str], dict[str, list[str]]]:
    """Return (intersection_ids, availability_by_method) for a dataset split."""

    avail_by_method, ids = intersect_available_ids(
        methods=list(methods),
        df=df_labels,
        target_col=target_col,
        split_json=split_json,
    )
    if logger is not None:
        log_split_intersection(
            logger,
            split_name=split_name,
            target_key=target_key,
            methods=list(methods),
            avail_by_method=avail_by_method,
            intersection_ids=ids,
        )
    return ids, avail_by_method
