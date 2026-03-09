"""Canonical project paths and environment overrides for H2MOF."""

from __future__ import annotations

import os
from pathlib import Path


def get_root() -> Path:
    """Return project root: env H2MOF_ROOT or inferred from package location."""
    env = os.environ.get("H2MOF_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


ROOT: Path = get_root()

CSV_PATH: Path = ROOT / "hmof_data.csv"
VOXEL_DIR: Path = ROOT / "hmof_voxels"
PC_DIR: Path = ROOT / "hmof_point_clouds"

OUTPUTS_DIR: Path = Path(os.environ.get("H2MOF_OUTPUTS_DIR", ROOT / "outputs")).resolve()
MODELS_DIR: Path = OUTPUTS_DIR / "models"

TRAIN_SPLIT: Path = ROOT / "train.json"
VAL_SPLIT: Path = ROOT / "validation.json"
TEST_SPLIT: Path = ROOT / "test.json"

TMP_CURVES_DIR: Path = OUTPUTS_DIR / "tmp_learning_curves"
PC_TMP_DIR: Path = TMP_CURVES_DIR / "pointclouds"
VOX_TMP_DIR: Path = TMP_CURVES_DIR / "voxels"
RF_TMP_DIR: Path = TMP_CURVES_DIR / "rf"


def method_outdir(method: str, target_key: str) -> Path:
    """Return ``<outputs>/models/<method>/<target_key>``."""
    if method not in ("rf", "voxels", "pointclouds"):
        raise ValueError(f"Unknown method: {method}")
    return MODELS_DIR / method / str(target_key)
