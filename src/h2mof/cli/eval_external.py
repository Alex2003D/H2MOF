"""Evaluate pre-trained models on an external dataset without retraining."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from h2mof.artifacts import ensure_contract_version, write_benchmark_summary, write_method_artifacts
from h2mof.cli_utils import add_method_toggles, selected_methods
from h2mof.execution import (
    available_ids_by_method,
    filter_labeled_ids,
    run_method_inference,
)
from h2mof.io import write_json
from h2mof.logging import get_logger
from h2mof.paths import MODELS_DIR, OUTPUTS_DIR
from h2mof.targets import target_col_from_key

logger = get_logger("eval_external")


def _external_outdirs(dataset: str) -> dict[str, Path]:
    """Return canonical output directories for one external dataset run."""
    base = OUTPUTS_DIR / "external" / dataset
    return {
        "dataset": base,
        "meta": base / "meta",
        "summary": base / "summary",
    }


def run(args: argparse.Namespace) -> None:
    """Run external evaluation with pre-trained 100 bar models."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_contract_version(OUTPUTS_DIR)

    methods = selected_methods(args)
    target_key = "100bar"
    target_col = target_col_from_key(target_key)
    logger.info("Starting external evaluation: dataset=%s target=%s.", args.dataset_name, target_key)

    df = pd.read_csv(args.csv, index_col="MOF_name")
    ids = (
        list(df.index)
        if args.ids_json is None
        else list(pd.read_json(args.ids_json).values.ravel())
    )
    ids = filter_labeled_ids(df, ids, target_col)

    pc_dir = Path(args.pc_dir).resolve() if args.pc_dir else None
    vox_dir = Path(args.voxels_dir).resolve() if args.voxels_dir else None

    avail_by_m, inter = available_ids_by_method(
        methods=methods,
        ids=ids,
        df_labels=df,
        target_col=target_col,
        asset_overrides={"pointclouds": pc_dir, "voxels": vox_dir},
        fallback_to_default_assets=False,
    )
    chosen_ids_by_m: dict[str, list[str]] = {}
    if args.intersection:
        for m in methods:
            chosen_ids_by_m[m] = inter
    else:
        chosen_ids_by_m = avail_by_m

    outdirs = _external_outdirs(args.dataset_name)
    for k in outdirs.values():
        k.mkdir(parents=True, exist_ok=True)

    write_json(outdirs["meta"] / "ids_used.json", {m: ids for m, ids in chosen_ids_by_m.items()})
    write_json(
        outdirs["meta"] / "run_meta.json",
        {
            "dataset": args.dataset_name,
            "target": target_key,
            "methods": methods,
            "csv": str(Path(args.csv).resolve()),
            "pc_dir": str(pc_dir) if pc_dir else None,
            "voxels_dir": str(vox_dir) if vox_dir else None,
            "intersection": bool(args.intersection),
        },
    )

    summary_rows: list[dict[str, object]] = []

    for m in methods:
        if not chosen_ids_by_m.get(m):
            logger.warning("No eligible IDs for method %s; skipping.", m)
            continue
        model_outdir = MODELS_DIR / m / target_key
        logger.info("Running external inference for method %s.", m)
        ids_m, y_true, y_pred = run_method_inference(
            method=m,
            outdir=model_outdir,
            test_ids=chosen_ids_by_m[m],
            target_col=target_col,
            df_labels=df,
            voxel_dir_override=vox_dir,
            pc_dir_override=pc_dir,
        )

        per_method_dir = outdirs["dataset"] / m / target_key
        metrics = write_method_artifacts(
            outdir=per_method_dir,
            ids=ids_m,
            y_true=y_true,
            y_pred=y_pred,
            method=m,
            target=target_key,
            split="external",
            run_meta={
                "dataset": args.dataset_name,
                "csv": str(Path(args.csv).resolve()),
                "intersection": bool(args.intersection),
                "model_outdir": str(model_outdir),
                "pc_dir": str(pc_dir) if pc_dir else None,
                "voxels_dir": str(vox_dir) if vox_dir else None,
            },
            predictions_name="predictions.csv",
            metrics_name="metrics.json",
        )
        summary_rows.append(
            {
                "dataset": args.dataset_name,
                "target": target_key,
                "method": m,
                "r2": metrics["r2"],
                "mae": metrics["mae"],
                "mse": metrics["mse"],
                "rmse": metrics["rmse"],
                "n_samples": metrics["n_samples"],
            }
        )

    if not summary_rows:
        raise RuntimeError("No methods had eligible IDs for external evaluation.")
    summary_path = write_benchmark_summary(outdir=outdirs["summary"], rows=summary_rows)
    logger.info("Finished external evaluation: summary=%s.", summary_path)


def add_subparser(sp: argparse._SubParsersAction) -> None:
    """Register the ``eval-external`` subcommand."""
    sub = sp.add_parser(
        "eval-external",
        help="Evaluate pre-trained models on an external dataset (100 bar only).",
        description=(
            "Load pre-trained models at 100 bar and run inference on an external dataset. "
            "Writes predictions + metrics under outputs/external/<name>/"
        ),
    )

    sub.add_argument(
        "--dataset-name", required=True, type=str, help="Name tag for outputs (e.g., tobacco)"
    )
    sub.add_argument("--csv", required=True, type=str, help="Path to external labels CSV")
    sub.add_argument(
        "--pc-dir", type=str, default=None, help="Path to external point clouds directory"
    )
    sub.add_argument(
        "--voxels-dir", type=str, default=None, help="Path to external voxels directory"
    )
    sub.add_argument(
        "--ids-json", type=str, default=None, help="Optional JSON list of IDs to evaluate"
    )
    sub.add_argument(
        "--intersection", action="store_true", help="Use intersection across selected methods"
    )

    add_method_toggles(sub)

    sub.set_defaults(func=run)
