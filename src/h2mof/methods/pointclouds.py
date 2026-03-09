"""PointNet training/inference using the AIdsorb stack."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from h2mof.constants import DEFAULT_BATCH_POINTS
from h2mof.evaluation import predict_loader
from h2mof.io import ensure_labels_csv, safe_symlink_dir, write_json
from h2mof.logging import get_logger
from h2mof.ml.torch_utils import auto_pin_memory, get_device, lightning_precision, loader_workers
from h2mof.paths import PC_DIR

logger = get_logger("methods.pointclouds")


def _write_split(outdir: Path, name: str, ids: Sequence[str]) -> None:
    """Write one split JSON file under ``outdir``."""
    write_json(outdir / f"{name}.json", ids)


def _ensure_source_dir(outdir: Path, override: str | Path | None = None) -> Path:
    """Ensure ``outdir/source`` points to point-cloud assets and return it."""
    target = Path(override).resolve() if override is not None else PC_DIR
    safe_symlink_dir(target, outdir / "source")
    return outdir / "source"


def _make_datamodule(labels_csv: Path, source: Path, target_col: str, *, shuffle: bool):
    """Build an AIdsorb datamodule configured for this project."""
    from aidsorb.data import Collator  # type: ignore
    from aidsorb.datamodules import PCDDataModule  # type: ignore
    from aidsorb.transforms import Center  # type: ignore

    cfg = {
        "num_workers": loader_workers(),
        "pin_memory": bool(auto_pin_memory()),
        "collate_fn": Collator(channels_first=True, mode="upsample", return_mask=False),
    }
    return PCDDataModule(
        path_to_X=str(source),
        path_to_Y=str(labels_csv),
        index_col="MOF_name",
        labels=[target_col],
        train_transform_x=Center(),
        eval_transform_x=Center(),
        shuffle=bool(shuffle),
        train_batch_size=int(DEFAULT_BATCH_POINTS),
        eval_batch_size=int(DEFAULT_BATCH_POINTS),
        config_dataloaders=cfg,
    )


def train_with_splits(
    outdir: Path,
    train_ids: Sequence[str],
    val_ids: Sequence[str],
    target_col: str,
    seed: int,
    epochs: int,
    df_labels: pd.DataFrame | None,
) -> Path:
    """Train PointNet via AIdsorb and return the checkpoint path."""

    if not PC_DIR.exists():
        raise FileNotFoundError(
            f"Point-cloud directory not found: {PC_DIR}. "
            "Create it via `aidsorb create ...` (see README)."
        )

    outdir.mkdir(parents=True, exist_ok=True)
    _write_split(outdir, "train", train_ids)
    _write_split(outdir, "validation", val_ids)

    source = _ensure_source_dir(outdir)
    labels_csv = ensure_labels_csv(df_labels, outdir)
    logger.info(
        "Starting point-cloud training: target=%s seed=%d epochs=%d train=%d validation=%d.",
        target_col,
        seed,
        epochs,
        len(train_ids),
        len(val_ids),
    )
    dm = _make_datamodule(labels_csv, source, target_col, shuffle=True)

    import lightning as L  # type: ignore
    import torch.nn as nn
    from aidsorb.litmodules import PCDLit  # type: ignore
    from aidsorb.modules import PointNet, PointNetClsHead  # type: ignore
    from lightning.pytorch.callbacks import ModelCheckpoint  # type: ignore
    from torchmetrics import MeanAbsoluteError, MetricCollection, R2Score  # type: ignore

    L.seed_everything(int(seed), workers=True)
    lit = PCDLit(
        model=PointNet(head=PointNetClsHead(n_outputs=1, dropout_rate=0.0)),
        criterion=nn.MSELoss(),
        metric=MetricCollection({"r2": R2Score(), "mae": MeanAbsoluteError()}),
        config_optimizer={
            "name": "Adam",
            "hparams": {"lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8},
        },
        config_scheduler=None,
    )

    trainer = L.Trainer(
        max_epochs=int(epochs),
        accelerator="auto",
        devices=1,
        precision=lightning_precision(get_device()),
        enable_model_summary=False,
        default_root_dir=str(outdir),
        callbacks=[
            ModelCheckpoint(
                monitor="val_r2",
                mode="max",
                save_top_k=1,
                save_last=False,
                dirpath=str(outdir),
                filename="best",
                auto_insert_metric_name=False,
            )
        ],
        logger=False,
    )
    trainer.fit(lit, datamodule=dm)

    best_ckpt_path = outdir / "best.ckpt"
    if not best_ckpt_path.exists():
        raise RuntimeError(f"Training finished without producing {best_ckpt_path}")
    logger.info("Finished point-cloud training: checkpoint=%s.", best_ckpt_path)
    return best_ckpt_path


def infer(
    outdir: Path,
    test_ids: Iterable[str],
    target_col: str,
    df_labels: pd.DataFrame | None,
    *,
    pc_dir_override: str | Path | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Predict using the best PointNet checkpoint and return ``(ids, y_true, y_pred)``."""
    if df_labels is None:
        raise ValueError("df_labels must be provided for PointNet inference.")
    requested_ids = list(test_ids)

    ckpt = outdir / "best.ckpt"
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing checkpoint at {ckpt}")

    source = _ensure_source_dir(outdir, pc_dir_override)
    labels_csv = ensure_labels_csv(df_labels, outdir)

    ids = [
        mid
        for mid in requested_ids
        if mid in df_labels.index and pd.notnull(df_labels.loc[mid, target_col])
    ]
    if not ids:
        raise RuntimeError("No valid test IDs with labels found for PointNet.")
    logger.info(
        "Starting point-cloud inference: target=%s requested_ids=%d usable_ids=%d.",
        target_col,
        len(requested_ids),
        len(ids),
    )

    # Write test split where AIdsorb expects it (next to `source`).
    _write_split(outdir, "test", ids)

    from aidsorb.litmodules import PCDLit  # type: ignore

    dm = _make_datamodule(labels_csv, source, target_col, shuffle=False)
    dm.setup("test")

    device = get_device()
    lit = PCDLit.load_from_checkpoint(
        str(ckpt),
        strict=True,
        map_location=device,
        weights_only=False,
    )
    model = getattr(lit, "model", None)
    model = model.to(device).eval()

    dl = dm.test_dataloader()
    trues_t, preds_t = predict_loader(model, dl)
    logger.info("Finished point-cloud inference: predictions=%d.", len(ids))
    return ids, trues_t.cpu().numpy().astype(float), preds_t.cpu().numpy().astype(float)
