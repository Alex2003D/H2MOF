"""Regression evaluation helpers shared by voxel and point-cloud models."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Protocol

import torch
import torchmetrics.functional as tmf
from torch import Tensor
from torch.utils.data import DataLoader


class _SupportsDevice(Protocol):
    """Minimal protocol for objects exposing a ``parameters`` iterator."""

    def parameters(self) -> Iterable[Tensor]:  # pragma: no cover - structural typing only
        ...


def _to_tensor_1d(values: Any) -> Tensor:
    """Return input values as a flattened CPU float32 tensor."""

    tensor = values.detach().clone() if isinstance(values, Tensor) else torch.tensor(values)
    return tensor.to(dtype=torch.float32, device="cpu").flatten()


def regression_metrics(
    y_true: Sequence[float] | Tensor | Iterable[float],
    y_pred: Sequence[float] | Tensor | Iterable[float],
) -> dict[str, float]:
    """Compute regression metrics (R², MAE, MSE, RMSE) using torchmetrics."""

    target = _to_tensor_1d(y_true)
    preds = _to_tensor_1d(y_pred)
    if preds.numel() != target.numel():
        raise ValueError("y_true and y_pred must have the same number of elements")

    r2_t = tmf.r2_score(preds, target)
    mae_t = tmf.mean_absolute_error(preds, target)
    mse_t = tmf.mean_squared_error(preds, target)
    rmse_t = torch.sqrt(mse_t)

    return {
        "r2": float(r2_t.item()),
        "mae": float(mae_t.item()),
        "mse": float(mse_t.item()),
        "rmse": float(rmse_t.item()),
    }


@torch.no_grad()
def evaluate_loader(
    model: _SupportsDevice,
    loader: DataLoader,
    criterion: torch.nn.Module,
) -> tuple[float, dict[str, float]]:
    """Evaluate a model on ``loader`` and return the average loss and metrics."""

    trues, preds = predict_loader(model, loader)
    avg_loss = float(criterion(preds, trues).item()) if trues.numel() else float("nan")
    metrics = regression_metrics(trues, preds)
    return avg_loss, metrics


@torch.inference_mode()
def predict_loader(model: _SupportsDevice, loader: DataLoader) -> tuple[Tensor, Tensor]:
    """Run inference over ``loader`` and return concatenated ``(y_true, y_pred)`` tensors."""

    device = next(model.parameters()).device
    preds: list[Tensor] = []
    trues: list[Tensor] = []
    model.eval()

    for batch_inputs, batch_targets in loader:
        predicted = model(batch_inputs.to(device, non_blocking=True)).ravel()
        preds.append(predicted.detach().to(dtype=torch.float32, device="cpu").flatten())
        trues.append(batch_targets.detach().to(dtype=torch.float32, device="cpu").flatten())

    return torch.cat(trues), torch.cat(preds)
