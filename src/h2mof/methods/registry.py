"""Central registry for H2MOF methods with a unified train/infer interface."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from h2mof.methods.pointclouds import (
    infer as infer_pointclouds,
    train_with_splits as train_pointclouds_with_splits,
)
from h2mof.methods.rf import (
    infer_from_dir as infer_rf_from_dir,
    train_with_splits as train_rf_with_splits,
)
from h2mof.methods.voxels import (
    infer as infer_voxels,
    train_with_splits as train_voxels_with_splits,
)
from h2mof.paths import PC_TMP_DIR, RF_TMP_DIR, VOX_TMP_DIR


@dataclass(frozen=True)
class MethodSpec:
    """Registered method metadata plus train/infer callables."""

    name: str
    label: str
    color: str
    marker: str
    tmp_dir: Path
    train: Callable[..., Path]
    infer: Callable[..., tuple[list[str], Any, Any]]


REGISTRY: dict[str, MethodSpec] = {
    "rf": MethodSpec(
        name="rf",
        label="RF",
        color="tab:blue",
        marker="o",
        tmp_dir=RF_TMP_DIR,
        train=train_rf_with_splits,
        infer=infer_rf_from_dir,
    ),
    "voxels": MethodSpec(
        name="voxels",
        label="RetNetV2",
        color="tab:orange",
        marker="s",
        tmp_dir=VOX_TMP_DIR,
        train=train_voxels_with_splits,
        infer=infer_voxels,
    ),
    "pointclouds": MethodSpec(
        name="pointclouds",
        label="PointNet",
        color="tab:green",
        marker="^",
        tmp_dir=PC_TMP_DIR,
        train=train_pointclouds_with_splits,
        infer=infer_pointclouds,
    ),
}
