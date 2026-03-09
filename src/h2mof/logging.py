"""Logging setup and deterministic seeding helpers."""

from __future__ import annotations

import logging
import os
from pathlib import Path

CONSOLE_FORMAT = "%(name)s | %(message)s"
FALLBACK_CONSOLE_FORMAT = "%(levelname).1s | %(name)s | %(message)s"
FILE_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(filename)s:%(lineno)d | %(message)s"
FILE_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str, log_dir: Path | None = None) -> logging.Logger:
    """Return a configured logger with console and file handlers."""
    logger = logging.getLogger(name)
    if getattr(logger, "_h2mof_configured", False):
        return logger

    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    level_name = os.environ.get("H2MOF_LOG_LEVEL", "INFO").upper()
    console_level = getattr(logging, level_name, logging.INFO)
    use_rich = os.environ.get("H2MOF_RICH", "1") != "0"
    try:
        if use_rich:
            from rich.logging import RichHandler  # type: ignore

            ch = RichHandler(markup=False, rich_tracebacks=True, show_time=False, show_path=False)
            ch.setLevel(console_level)
            ch.setFormatter(logging.Formatter(CONSOLE_FORMAT))
        else:
            raise ImportError()
    except Exception:
        ch = logging.StreamHandler()
        ch.setLevel(console_level)
        ch.setFormatter(logging.Formatter(FALLBACK_CONSOLE_FORMAT))
    logger.addHandler(ch)

    from .paths import OUTPUTS_DIR

    logs_dir = Path(log_dir) if log_dir else (OUTPUTS_DIR / "logs")
    logs_dir.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(logs_dir / f"{name}.log", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(
        logging.Formatter(
            fmt=FILE_FORMAT,
            datefmt=FILE_DATE_FORMAT,
        )
    )
    logger.addHandler(fh)
    logger._h2mof_configured = True  # type: ignore[attr-defined]

    return logger


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch for reproducible runs."""
    try:
        import random

        import numpy as np
    except Exception:
        random = None  # type: ignore
        np = None  # type: ignore

    try:
        import torch
    except Exception:
        torch = None  # type: ignore

    if random:
        random.seed(seed)
    if np is not None:
        np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        try:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except Exception:
            pass
