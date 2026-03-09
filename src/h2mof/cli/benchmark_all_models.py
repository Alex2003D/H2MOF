"""Train selected methods and write data artifacts (no figure rendering)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from h2mof.artifacts import ensure_contract_version, write_benchmark_summary, write_method_artifacts
from h2mof.cli_utils import resolve_epoch_overrides, selected_methods
from h2mof.data import load_labels_df
from h2mof.logging import get_logger, seed_everything
from h2mof.methods.registry import REGISTRY
from h2mof.paths import OUTPUTS_DIR, TEST_SPLIT, TRAIN_SPLIT, VAL_SPLIT, method_outdir
from h2mof.targets import (
    ensure_target_columns,
    ordered_unique_targets,
    target_col_from_key,
    target_label,
)
from h2mof.workflows import collect_split_intersections, run_method_cycle


def run(args: argparse.Namespace) -> None:
    """Run all selected methods for the requested targets and write benchmark artifacts."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_contract_version(OUTPUTS_DIR)

    logger = get_logger("benchmark_all_models")
    seed_everything(args.seed)

    df_labels = load_labels_df()
    targets = ordered_unique_targets(args.targets)
    ensure_target_columns(df_labels, targets)

    summary_rows: list[dict[str, object]] = []
    for target_key in targets:
        summary_rows.extend(_process_target(target_key, args, df_labels, logger))

    out = write_benchmark_summary(outdir=OUTPUTS_DIR / "benchmarks", rows=summary_rows)
    logger.info("Saved benchmark summary CSV: %s", out)


def add_subparser(sp: argparse._SubParsersAction) -> None:
    """Register the 'bench' subcommand."""
    sub = sp.add_parser(
        "bench",
        help="Train all selected methods and write artifact files.",
        description=(
            "Use identical train/val/test IDs across methods, export predictions + metrics, "
            "and write a benchmark summary table."
        ),
    )
    from h2mof.cli_utils import add_common_args, add_dl_epoch_args, add_method_toggles

    add_common_args(sub)
    add_dl_epoch_args(sub)
    add_method_toggles(sub)
    sub.set_defaults(func=run)


def _process_target(
    target_key: str, args: argparse.Namespace, df_labels: pd.DataFrame, logger: logging.Logger
) -> list[dict[str, object]]:
    """Train and evaluate selected methods for one target."""

    logger.info("Processing target: %s", target_label(target_key))

    def _method_outdir(name: str) -> Path:
        od = method_outdir(name, target_key)
        od.mkdir(parents=True, exist_ok=True)
        return od

    methods = selected_methods(args)
    target_col = target_col_from_key(target_key)

    intersections = collect_split_intersections(
        split_paths={
            "TRAIN": TRAIN_SPLIT,
            "VALIDATION": VAL_SPLIT,
            "TEST": TEST_SPLIT,
        },
        methods=methods,
        df_labels=df_labels,
        target_col=target_col,
        target_key=target_key,
        logger=logger,
    )
    tr_ids = intersections["TRAIN"]
    va_ids = intersections["VALIDATION"]
    te_ids = intersections["TEST"]

    if not tr_ids or not va_ids or not te_ids:
        raise RuntimeError("Empty intersection across splits.")

    epochs = resolve_epoch_overrides(args, methods)
    rows: list[dict[str, object]] = []

    for name in methods:
        pretty = REGISTRY[name].label
        logger.info("Training %s for %s.", pretty, target_label(target_key))

        ids, y_true, y_pred = run_method_cycle(
            method=name,
            target_key=target_key,
            target_col=target_col,
            seed=int(args.seed),
            epochs=epochs[name],
            df_labels=df_labels,
            outdir=_method_outdir(name),
            train_ids=tr_ids,
            val_ids=va_ids,
            eval_ids=te_ids,
        )

        metrics = write_method_artifacts(
            outdir=_method_outdir(name),
            ids=ids,
            y_true=y_true,
            y_pred=y_pred,
            method=name,
            target=target_key,
            split="test",
            run_meta={
                "seed": int(args.seed),
                "epochs": int(epochs[name]),
                "target_col": target_col,
                "train_split": str(TRAIN_SPLIT),
                "validation_split": str(VAL_SPLIT),
                "test_split": str(TEST_SPLIT),
                "train_size": len(tr_ids),
                "validation_size": len(va_ids),
                "test_size": len(te_ids),
            },
        )
        rows.append(
            {
                "target": target_key,
                "method": name,
                "r2": metrics["r2"],
                "mae": metrics["mae"],
                "mse": metrics["mse"],
                "rmse": metrics["rmse"],
                "n_samples": metrics["n_samples"],
            }
        )

    return rows
