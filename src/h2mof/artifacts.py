"""Artifact writers for pipeline outputs (no plotting)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .evaluation import regression_metrics
from .io import write_json

ARTIFACT_SCHEMA_VERSION = "1.0.0"


def ensure_contract_version(outputs_dir: Path) -> None:
    """Write the artifact schema version marker under ``outputs/contracts``."""

    write_json(
        outputs_dir / "contracts" / "artifact_schema_version.json",
        {"version": ARTIFACT_SCHEMA_VERSION},
    )


def prediction_frame(
    *,
    ids: Sequence[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    method: str,
    target: str,
    split: str,
) -> pd.DataFrame:
    """Build a canonical predictions dataframe."""

    truth = np.asarray(y_true, dtype=float).reshape(-1)
    pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if len(ids) != truth.size or truth.size != pred.size:
        raise ValueError("ids, y_true, and y_pred must have identical lengths")

    return pd.DataFrame(
        {
            "MOF_name": [str(mid) for mid in ids],
            "y_true": truth,
            "y_pred": pred,
            "residual": truth - pred,
            "split": str(split),
            "method": str(method),
            "target": str(target),
        }
    )


def metrics_payload(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    method: str,
    target: str,
) -> dict[str, float | int | str]:
    """Compute canonical metrics payload for one method/target run."""

    metrics = regression_metrics(y_true, y_pred)
    payload: dict[str, float | int | str] = {
        "method": str(method),
        "target": str(target),
        "n_samples": int(np.asarray(y_true).reshape(-1).size),
    }
    payload.update({k: float(v) for k, v in metrics.items()})
    return payload


def write_method_artifacts(
    *,
    outdir: Path,
    ids: Sequence[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    method: str,
    target: str,
    split: str,
    run_meta: Mapping[str, Any],
    predictions_name: str = "test_predictions.csv",
    metrics_name: str = "test_metrics.json",
) -> dict[str, float | int | str]:
    """Write predictions/metrics/meta artifacts for one method + target."""

    outdir.mkdir(parents=True, exist_ok=True)
    frame = prediction_frame(
        ids=ids,
        y_true=y_true,
        y_pred=y_pred,
        method=method,
        target=target,
        split=split,
    )
    frame.to_csv(outdir / predictions_name, index=False)

    metrics = metrics_payload(y_true=y_true, y_pred=y_pred, method=method, target=target)
    write_json(outdir / metrics_name, metrics)

    payload = {
        **dict(run_meta),
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": str(method),
        "target": str(target),
        "split": str(split),
    }
    write_json(outdir / "run_meta.json", payload)
    return metrics


def write_benchmark_summary(
    *,
    outdir: Path,
    rows: Sequence[Mapping[str, Any]],
) -> Path:
    """Write a benchmark-wide summary CSV."""

    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "summary_metrics.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def write_learning_curve_artifacts(
    *,
    outdir: Path,
    target: str,
    all_scores: Mapping[str, Mapping[int, Sequence[float]]],
) -> tuple[Path, Path]:
    """Write long-form per-run learning-curve scores + summary JSON."""

    outdir.mkdir(parents=True, exist_ok=True)
    long_rows: list[dict[str, Any]] = []
    summary: dict[str, dict[str, dict[str, float]]] = {}

    for method, per_size in all_scores.items():
        summary.setdefault(method, {})
        for size, scores in sorted(per_size.items()):
            run_scores = [float(x) for x in scores]
            for run_idx, score in enumerate(run_scores, start=1):
                long_rows.append(
                    {
                        "target": str(target),
                        "method": str(method),
                        "train_size": int(size),
                        "repeat_index": int(run_idx),
                        "r2": float(score),
                    }
                )
            if run_scores:
                mean = float(np.mean(run_scores))
                std = float(np.std(run_scores, ddof=1)) if len(run_scores) > 1 else 0.0
            else:
                mean = float("nan")
                std = float("nan")
            summary[method][str(int(size))] = {
                "mean": mean,
                "std": std,
                "n_runs": int(len(run_scores)),
            }

    long_csv = outdir / "learning_curves.csv"
    pd.DataFrame(long_rows).to_csv(long_csv, index=False)
    summary_json = outdir / "learning_curves_summary.json"
    write_json(
        summary_json,
        {
            "target": str(target),
            "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "scores": summary,
        },
    )
    return long_csv, summary_json
