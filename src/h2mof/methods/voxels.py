"""Voxel-based RetNetV2 training and inference."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from h2mof.constants import (
    DEFAULT_BATCH_VOXELS,
    DEFAULT_VOXEL_LR,
)
from h2mof.data import compute_boltzmann_stats_by_ids
from h2mof.evaluation import evaluate_loader, predict_loader
from h2mof.io import ensure_labels_csv, write_json
from h2mof.ml.torch_utils import (
    AmpConfig,
    compile_if_available,
    get_device,
    make_loader,
    maybe_amp,
    name_to_index,
    select_by_name,
)
from h2mof.ml.voxels.dataset import RandomDataAugmentation, VoxelDataset
from h2mof.ml.voxels.model import RetNetV2
from h2mof.paths import VOXEL_DIR


def _setup_datasets_and_loaders(
    labels_csv_path: Path,
    target_col: str,
    train_stats: dict[str, float],
    train_ids: Sequence[str],
    val_ids: Sequence[str],
    batch_size: int,
    seed: int,
) -> tuple[DataLoader, DataLoader, int, int]:
    """Create train/val datasets and loaders with data augmentation on train."""

    ds_train = VoxelDataset(
        str(labels_csv_path),
        str(VOXEL_DIR),
        target_column=target_col,
        transform=RandomDataAugmentation(),
        train_stats=train_stats,
    )
    ds_eval = VoxelDataset(
        str(labels_csv_path),
        str(VOXEL_DIR),
        target_column=target_col,
        transform=None,
        train_stats=train_stats,
    )
    tr_idx = select_by_name(train_ids, name_to_index(ds_train.mof_names))
    va_idx = select_by_name(val_ids, name_to_index(ds_eval.mof_names))
    train_ds = Subset(ds_train, tr_idx)
    val_ds = Subset(ds_eval, va_idx)
    train_loader = make_loader(train_ds, batch_size=int(batch_size), shuffle=True, seed=int(seed))
    val_loader = make_loader(val_ds, batch_size=int(batch_size), shuffle=False, seed=int(seed))
    return train_loader, val_loader, len(train_ds), len(val_ds)


def _create_model_and_optimizer(
    device: torch.device,
    lr: float = DEFAULT_VOXEL_LR,
) -> tuple[torch.nn.Module, optim.Optimizer, nn.Module]:
    """Instantiate RetNetV2, optimizer, and MSE loss; compile when available."""

    model = RetNetV2().to(device)
    model_compiled = compile_if_available(model)
    optimizer = optim.Adam(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    criterion = nn.MSELoss()
    return model_compiled, optimizer, criterion


def _train_epoch(
    model: torch.nn.Module,
    loader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    amp: AmpConfig,
) -> float:
    """Train for one epoch and return mean training loss."""

    import math

    from tqdm.auto import tqdm

    model.train()
    running_loss = 0.0
    n_batches = 0
    pbar = tqdm(loader, desc="train", leave=False)
    for step, (X, y) in enumerate(pbar, start=1):
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=amp.enabled, dtype=amp.dtype):
            pred = model(X).ravel()
            loss = criterion(pred, y)
        loss_value = float(loss.item())
        if not math.isfinite(loss_value):
            raise RuntimeError("Detected non-finite loss during training.")

        if amp.scaler is not None and amp.enabled:
            amp.scaler.scale(loss).backward()
            amp.scaler.step(optimizer)
            amp.scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += loss_value
        n_batches = step
        if step % 10 == 0:
            pbar.set_postfix(loss=f"{(running_loss / step):.4f}")

    return (running_loss / n_batches) if n_batches else float("nan")


def train_with_splits(
    outdir: Path,
    train_ids: Sequence[str],
    val_ids: Sequence[str],
    target_col: str,
    seed: int,
    epochs: int,
    df_labels: pd.DataFrame | None,
    batch_size: int = DEFAULT_BATCH_VOXELS,
    lr: float = DEFAULT_VOXEL_LR,
) -> Path:
    """Train RetNetV2 and save the best checkpoint under ``outdir``."""
    from h2mof.logging import get_logger, seed_everything

    outdir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("methods.voxels")
    seed_everything(seed)
    device = get_device()
    if df_labels is None:
        raise ValueError("df_labels must be provided for voxel training.")
    logger.info(
        "Starting voxel training: target=%s seed=%d epochs=%d batch_size=%d lr=%.2e device=%s.",
        target_col,
        seed,
        epochs,
        batch_size,
        lr,
        str(device),
    )

    # Compute standardization stats from training IDs only.
    train_stats = compute_boltzmann_stats_by_ids(train_ids, VOXEL_DIR)
    write_json(outdir / "train_stats.json", train_stats)

    labels_csv = ensure_labels_csv(df_labels, outdir)

    train_loader, val_loader, n_tr, n_va = _setup_datasets_and_loaders(
        labels_csv,
        target_col,
        train_stats,
        train_ids,
        val_ids,
        int(batch_size),
        int(seed),
    )
    logger.info("Prepared datasets: train=%d validation=%d.", n_tr, n_va)

    model, optimizer, criterion = _create_model_and_optimizer(device, lr=lr)
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if getattr(p, "requires_grad", True))
    logger.info("Initialized RetNetV2: total_params=%d trainable_params=%d.", n_params, n_trainable)

    # Start the output bias at the train-target mean to speed convergence.
    base_model = getattr(model, "_orig_mod", model)
    raw_mean = float(df_labels.loc[list(train_ids), target_col].mean())
    base_model.set_output_bias(raw_mean)

    amp = maybe_amp(device)

    best_r2 = float("-inf")
    best_path = outdir / "best_model.pth"

    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter  # type: ignore

        writer = SummaryWriter(log_dir=str(outdir / "tb"))
        logger.info("TensorBoard log directory: %s", outdir / "tb")
    except Exception:
        logger.debug("TensorBoard is unavailable; continuing without it.")

    import time as _time

    for e in range(int(epochs)):
        t0 = _time.time()
        train_loss = _train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            amp,
        )
        val_loss, val_mets = evaluate_loader(model, val_loader, criterion)
        val_r2 = float(val_mets["r2"])
        lr_now = float(optimizer.param_groups[0]["lr"])
        elapsed = _time.time() - t0
        logger.info(
            (
                "Epoch %03d/%03d: train_loss=%.4f val_loss=%.4f val_r2=%.4f "
                "lr=%.3e time=%.1fs."
            ),
            e + 1,
            int(epochs),
            train_loss,
            val_loss,
            val_r2,
            lr_now,
            elapsed,
        )
        if writer is not None:
            writer.add_scalar("loss/train", train_loss, e + 1)
            writer.add_scalar("loss/val", val_loss, e + 1)
            writer.add_scalar("r2/val", val_r2, e + 1)
            writer.add_scalar("lr", lr_now, e + 1)
            writer.flush()
        if val_r2 > best_r2:
            prev = best_r2
            best_r2 = val_r2
            base_model = getattr(model, "_orig_mod", model)
            torch.save(base_model.state_dict(), best_path)
            logger.info(
                "Updated best checkpoint: prev_val_r2=%.4f new_val_r2=%.4f path=%s.",
                prev,
                best_r2,
                str(best_path),
            )
    if not best_path.exists():
        base_model = getattr(model, "_orig_mod", model)
        torch.save(base_model.state_dict(), best_path)
    if writer is not None:
        writer.close()
    logger.info("Finished voxel training: best_val_r2=%.4f.", best_r2)

    meta = {
        "target": target_col,
        "seed": int(seed),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "optimizer": "adam",
    }
    (outdir / "meta.json").write_text(json.dumps(meta, indent=2))
    return outdir


def infer(
    outdir: Path,
    test_ids: Iterable[str],
    target_col: str,
    df_labels: pd.DataFrame | None,
    *,
    voxel_dir_override: str | Path | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Load the best checkpoint and return ``(ids, y_true, y_pred)``."""
    from h2mof.io import read_json
    from h2mof.logging import get_logger

    if df_labels is None:
        raise ValueError("df_labels must be provided for voxel inference.")
    logger = get_logger("methods.voxels")
    device = get_device()
    logger.info("Starting voxel inference: device=%s requested_ids=%d.", str(device), len(test_ids))

    model = RetNetV2().to(device)
    sd = torch.load(outdir / "best_model.pth", map_location=device)
    model.load_state_dict(sd)
    model = compile_if_available(model)

    train_stats = read_json(outdir / "train_stats.json")
    labels_csv = ensure_labels_csv(df_labels, outdir)

    voxel_dir = Path(voxel_dir_override) if voxel_dir_override is not None else VOXEL_DIR
    base = VoxelDataset(
        str(labels_csv),
        str(voxel_dir),
        target_column=target_col,
        transform=None,
        train_stats=train_stats,
    )
    idx = name_to_index(base.mof_names)
    te_idx = select_by_name(test_ids, idx)
    ids = [base.mof_names[i] for i in te_idx]

    loader = make_loader(Subset(base, te_idx), batch_size=DEFAULT_BATCH_VOXELS, shuffle=False)
    logger.info(
        "Prepared inference loader: samples=%d batch_size=%d.",
        len(te_idx),
        int(DEFAULT_BATCH_VOXELS),
    )

    y_true_t, y_pred_t = predict_loader(model, loader)
    y_true = y_true_t.cpu().numpy().astype(float)
    y_pred = y_pred_t.cpu().numpy().astype(float)
    logger.info("Finished voxel inference: predictions=%d.", y_true.size)
    return ids, y_true, y_pred
