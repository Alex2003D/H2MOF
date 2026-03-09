"""Data helpers: feature lists, split loading, statistics, and target naming."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from h2mof.execution import available_ids_by_method
from h2mof.io import read_json

from .constants import BOLTZMANN_TEMP
from .paths import CSV_PATH

# Geometric descriptors consumed by the random-forest baseline.
FEATURES: list[str] = [
    "void_fraction",
    "surface_area_m2cm3",
    "surface_area_m2g",
    "pld",
    "lcd",
]


def boltzmann_transform(array: np.ndarray, temperature: float) -> np.ndarray:
    """Apply the Boltzmann transform ``exp(-E / T)`` elementwise."""

    factor = 1.0 / float(temperature)
    return np.exp(-factor * array)


def load_labels_df() -> pd.DataFrame:
    """Load the project labels CSV indexed by ``MOF_name``."""

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Missing CSV at {CSV_PATH}. Run build_hmof_labels.py first.")
    return pd.read_csv(CSV_PATH, index_col="MOF_name")


def load_split_ids(path: Path) -> list[str]:
    """Load MOF identifiers from ``path``."""

    ids = read_json(path)
    if not isinstance(ids, list) or not all(isinstance(mid, str) for mid in ids):
        raise TypeError(f"{path} must be a JSON list of MOF IDs.")
    return ids


def compute_boltzmann_stats_by_ids(
    ids: Iterable[str],
    voxel_dir: str | Path,
    temp: float = BOLTZMANN_TEMP,
) -> dict[str, float]:
    """Compute global mean/std of ``exp(-E/T)`` over the selected voxel grids."""

    voxel_dir = Path(voxel_dir)
    count = 0
    mean = 0.0
    m2 = 0.0

    for mof_id in ids:
        grid_path = voxel_dir / f"{mof_id}.npy"
        if not grid_path.exists():
            continue

        values = np.load(str(grid_path), mmap_mode="r")
        transformed = boltzmann_transform(values, temp).ravel()
        n = transformed.size
        if n == 0:
            continue

        segment_mean = float(np.mean(transformed))
        segment_var = float(np.var(transformed))
        segment_m2 = segment_var * n
        new_count = count + n
        delta = segment_mean - mean
        mean = mean + delta * (n / new_count)
        m2 = m2 + segment_m2 + (delta * delta) * (count * n / new_count)
        count = new_count

    if count < 2:
        raise ValueError("Not enough voxel data to compute statistics.")

    variance = m2 / (count - 1)
    return {"mean": float(mean), "std": float(np.sqrt(variance))}


def intersect_available_ids(
    methods: Sequence[str],
    df: pd.DataFrame,
    target_col: str,
    split_json: Path,
) -> tuple[dict[str, list[str]], list[str]]:
    """Return per-method availability and the intersection across all methods."""

    ids = load_split_ids(split_json)
    availability, intersection = available_ids_by_method(
        methods=methods,
        ids=ids,
        df_labels=df,
        target_col=target_col,
    )
    return availability, intersection
