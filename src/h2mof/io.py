"""File I/O helpers for labels, symlinks, and JSON payloads."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from .logging import get_logger
from .paths import CSV_PATH

logger = get_logger("h2mof.io")


def ensure_labels_csv(df_labels: pd.DataFrame | None, outdir: Path) -> Path:
    """Return a CSV file containing labels for downstream consumers."""

    if df_labels is None:
        return CSV_PATH

    outdir.mkdir(parents=True, exist_ok=True)
    tmp_csv = outdir / "labels_infer.csv"
    df_labels.to_csv(tmp_csv)
    return tmp_csv


def safe_symlink_dir(src: Path, dst: Path) -> None:
    """Create a directory symlink at ``dst`` pointing to ``src``."""

    src = src.resolve()

    if dst.is_symlink():
        if Path(os.path.realpath(dst)) == src:
            return
        dst.unlink()
    elif dst.exists():
        if dst.is_dir():
            try:
                next(dst.iterdir())
            except StopIteration:
                dst.rmdir()  # empty dir
            else:
                raise RuntimeError(
                    f"Destination exists and is a non-empty directory: {dst}. "
                    "Delete it if you want this run to manage a symlink here."
                )
        else:
            raise RuntimeError(f"Destination exists and is not a directory: {dst}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(src, target_is_directory=True)


def write_json(path: Path, data: Any, *, atomic: bool = False) -> None:
    """Write JSON payloads with optional atomic replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not atomic:
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        return

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def read_json(path: Path) -> Any:
    """Load JSON from ``path`` and return the decoded object."""
    with open(path) as file:
        return json.load(file)
