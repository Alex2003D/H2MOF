"""Torch/device helpers used across voxel and point-cloud pipelines."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import torch

from h2mof.constants import DEFAULT_NUM_WORKERS
from h2mof.logging import get_logger

logger = get_logger("h2mof.ml.torch_utils")

_device: torch.device | None = None
_workers_supported: bool | None = None
_warned_workers_fallback = False


def get_device() -> torch.device:
    """Return the preferred device (CUDA > MPS > CPU), cached after first call."""
    global _device
    if _device is not None:
        return _device

    if torch.cuda.is_available():
        _device = torch.device("cuda")
        try:
            name = torch.cuda.get_device_name()
        except Exception:
            name = "CUDA GPU"
        with contextlib.suppress(Exception):
            torch.set_float32_matmul_precision("high")
        logger.info("Using device: %s", name)
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        _device = torch.device("mps")
        logger.info("Using device: Apple Metal (MPS)")
    else:
        _device = torch.device("cpu")
        logger.info("Using device: CPU")
    return _device


def auto_pin_memory() -> bool:
    """Heuristic for DataLoader(pin_memory): True on CUDA, else False."""
    return bool(torch.cuda.is_available())


def _default_num_workers() -> int:
    """Workers from $H2MOF_NUM_WORKERS or DEFAULT_NUM_WORKERS; never negative."""
    try:
        import os

        v = int(os.environ.get("H2MOF_NUM_WORKERS", str(DEFAULT_NUM_WORKERS)))
    except Exception:
        v = DEFAULT_NUM_WORKERS
    return max(0, v)


def _seed_worker(worker_id: int):
    """Seed each DataLoader worker from the loader RNG state."""
    import random

    import numpy as np
    import torch

    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def _supports_multiprocessing_workers() -> bool:
    """Return whether multiprocessing worker primitives are available."""
    global _workers_supported
    if _workers_supported is not None:
        return _workers_supported

    try:
        import multiprocessing as mp

        lock = mp.get_context().Lock()
        del lock
        _workers_supported = True
    except Exception:
        _workers_supported = False
    return _workers_supported


def make_loader(
    dataset,
    *,
    batch_size: int,
    shuffle: bool,
    collate_fn: Callable | None = None,
    seed: int | None = None,
    num_workers: int | None = None,
):
    """DataLoader with reproducible RNG and sensible defaults."""
    import os

    import torch
    from torch.utils.data import DataLoader

    gen = torch.Generator()
    if seed is not None:
        gen.manual_seed(int(seed))
    else:
        gen.manual_seed(int(os.environ.get("PYTHONHASHSEED", "42")))
    workers = _default_num_workers() if num_workers is None else max(0, int(num_workers))
    if workers > 0 and not _supports_multiprocessing_workers():
        global _warned_workers_fallback
        if not _warned_workers_fallback:
            logger.warning(
                "Multiprocessing DataLoader workers unavailable in this environment; falling back to num_workers=0."
            )
            _warned_workers_fallback = True
        workers = 0
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=auto_pin_memory(),
        num_workers=workers,
        persistent_workers=bool(workers > 0),
        collate_fn=collate_fn,
        generator=gen,
        worker_init_fn=_seed_worker,
    )


def amp_settings_for(device: torch.device) -> tuple[bool, torch.dtype]:
    """Return ``(enabled, dtype)`` autocast settings for the given device."""
    if device.type == "cuda":
        try:
            bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        except Exception:
            bf16_ok = False
        return True, (torch.bfloat16 if bf16_ok else torch.float16)
    return False, torch.float32


def compile_if_available(model: torch.nn.Module) -> torch.nn.Module:
    """Return torch.compile(model) when available; otherwise return model unchanged."""
    try:
        return torch.compile(model)  # type: ignore
    except Exception:
        return model


def lightning_precision(device: torch.device | None = None) -> str:
    """Return recommended Lightning precision for the given device."""
    dev = device or get_device()
    if dev.type == "cuda":
        try:
            bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        except Exception:
            bf16_ok = False
        return "bf16-mixed" if bf16_ok else "16-mixed"
    return "32-true"


def loader_workers() -> int:
    """Number of DataLoader workers using CLI/env defaults."""

    return int(_default_num_workers())


@dataclass(frozen=True)
class AmpConfig:
    enabled: bool
    dtype: torch.dtype
    scaler: torch.amp.GradScaler | None


def maybe_amp(device: torch.device) -> AmpConfig:
    """Return autocast/scaler configuration for the current device."""

    use_amp, amp_dtype = amp_settings_for(device)
    scaler: torch.amp.GradScaler | None
    if use_amp and device.type == "cuda":
        scaler = torch.amp.GradScaler("cuda", enabled=True)  # type: ignore[arg-type]
    else:
        scaler = None
    return AmpConfig(enabled=use_amp, dtype=amp_dtype, scaler=scaler)


def name_to_index(names: Sequence[str]) -> dict[str, int]:
    """Map MOF/ID names to dataset indices."""

    return {name: idx for idx, name in enumerate(names)}


def select_by_name(ids: Sequence[str], index_map: Mapping[str, int]) -> list[int]:
    """Convert IDs to indices using ``index_map``; drop unknown IDs."""

    return [index_map[i] for i in ids if i in index_map]
