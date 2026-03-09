"""Datasets and simple augmentation for 3D energy voxels."""

from __future__ import annotations

import random
from collections.abc import Callable
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from h2mof.constants import BOLTZMANN_TEMP
from h2mof.data import boltzmann_transform
from h2mof.logging import get_logger


class VoxelDataset(Dataset):
    """MOF labels paired with 3D voxel tensors ``(X, y)``."""

    def __init__(
        self,
        csv_path: str,
        voxel_dir: str | Path,
        target_column: str = "H2_adsorption_100bar",
        transform: Callable | None = None,
        boltzmann_temp: float = BOLTZMANN_TEMP,
        train_stats: dict | None = None,
    ):
        self.df = pd.read_csv(csv_path, index_col="MOF_name")
        self.voxel_dir = Path(voxel_dir)
        self.target_column = target_column
        self.transform = transform
        self.boltzmann_temp = float(boltzmann_temp)
        self.train_stats = train_stats
        self.logger = get_logger("h2mof.ml.voxels.data")

        names = self.df.index.tolist()
        has_file = [(self.voxel_dir / f"{n}.npy").exists() for n in names]
        self.mof_names = [n for n, ok in zip(names, has_file, strict=False) if ok]
        if not all(has_file):
            missing = [n for n, ok in zip(names, has_file, strict=False) if not ok]
            self.logger.debug(
                "Missing voxel files for %d MOFs; skipping them. Example IDs: %s",
                len(missing),
                missing[:5],
            )

        self.df = self.df.loc[self.mof_names]
        self.labels = self.df[self.target_column].to_numpy(dtype=np.float32, copy=True)

    def __len__(self) -> int:
        return len(self.mof_names)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        mof_name = self.mof_names[idx]
        voxel_path = self.voxel_dir / f"{mof_name}.npy"

        voxel_data = np.load(str(voxel_path), mmap_mode="r")

        voxel_data = boltzmann_transform(voxel_data, self.boltzmann_temp)

        if self.train_stats:
            voxel_data = (voxel_data - self.train_stats["mean"]) / self.train_stats["std"]

        voxel_data = voxel_data.astype(np.float32, copy=False)[np.newaxis, ...]
        voxel_tensor = torch.from_numpy(voxel_data)

        label_tensor = torch.tensor(float(self.labels[idx]), dtype=torch.float32)

        if self.transform:
            voxel_tensor = self.transform(voxel_tensor)

        return voxel_tensor, label_tensor


class RandomDataAugmentation:
    """Apply one of: identity, 90° rotation, axis swap, or single-axis flip."""

    def __init__(self):
        self._pairs = tuple(combinations((1, 2, 3), 2))
        self.ops = [
            lambda x: x,
            lambda x: torch.rot90(
                x,
                k=random.choice((-1, 1)),
                dims=random.choice(self._pairs),
            ),
            lambda x: torch.transpose(
                x,
                *random.choice(self._pairs),
            ),
            lambda x: torch.flip(x, [random.choice((1, 2, 3))]),
        ]

    def __call__(self, sample: torch.Tensor) -> torch.Tensor:
        return random.choice(self.ops)(sample)
