"""CLI subcommand for generating learning-curve data artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from h2mof.artifacts import ensure_contract_version, write_learning_curve_artifacts
from h2mof.cli_utils import resolve_epoch_overrides, selected_methods
from h2mof.curve_runs import (
    ResumeStore,
    adapter_from_registry,
    build_learning_curve_runs,
    compute_bins_for_ids,
    run_learning_curve_runs,
)
from h2mof.data import load_labels_df
from h2mof.logging import get_logger, seed_everything
from h2mof.paths import OUTPUTS_DIR, TRAIN_SPLIT, VAL_SPLIT
from h2mof.targets import (
    ensure_target_columns,
    ordered_unique_targets,
    target_col_from_key,
    target_label,
)
from h2mof.workflows import collect_split_intersections


def _configure_parser(p: argparse.ArgumentParser) -> None:
    """Attach arguments for the learning-curve command."""
    p.add_argument("--sizes", type=int, nargs="+", default=[100, 250, 500, 1000, 5000, 25000, 50000])

    from h2mof.cli_utils import add_common_args, add_dl_epoch_args, add_method_toggles

    add_common_args(p)
    p.add_argument("--repeats", type=int, nargs="+", default=[10, 10, 10, 5, 5, 3, 3])
    add_method_toggles(p)
    add_dl_epoch_args(p)
    p.add_argument("--val-frac", type=float, default=0.10)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--resume-dir", type=str, default=str(OUTPUTS_DIR / "resume"))


def add_subparser(sp) -> None:
    """Register the ``curves`` subcommand on a parent ArgumentParser."""
    sub = sp.add_parser(
        "curves",
        help="Generate learning-curve artifacts for RF, RetNetV2, and PointNet.",
        description="Generate learning-curve artifacts (CSV + summary JSON) for RF/RetNetV2/PointNet.",
    )
    _configure_parser(sub)
    sub.set_defaults(func=_run_from_args)


def _run_from_args(args: argparse.Namespace) -> None:
    """Run learning-curve experiments for all requested targets."""
    OUTPUTS_DIR.mkdir(exist_ok=True, parents=True)
    ensure_contract_version(OUTPUTS_DIR)
    logger = get_logger("learning_curves")
    seed_everything(args.seed)

    methods = selected_methods(args)

    df = load_labels_df()
    targets = ordered_unique_targets(args.targets)
    ensure_target_columns(df, targets)
    resume_store = ResumeStore(Path(args.resume_dir) if args.resume else None)

    repeats_by_size = _resolve_repeats(list(args.sizes), list(args.repeats))

    for target_key in targets:
        _log_section_header(logger, target_key)
        target_col = target_col_from_key(target_key)

        intersections = collect_split_intersections(
            split_paths={"TRAIN": TRAIN_SPLIT, "VALIDATION": VAL_SPLIT},
            methods=methods,
            df_labels=df,
            target_col=target_col,
            target_key=target_key,
            logger=logger,
        )
        intersection_ids = intersections["TRAIN"]
        if not intersection_ids:
            continue

        eval_ids = intersections["VALIDATION"]
        if not eval_ids:
            logger.warning(
                "No validation IDs available for evaluation; skipping target %s.",
                target_key,
            )
            continue

        runs_by_size, supported_sizes = _prepare_learning_curve_runs(
            args,
            intersection_ids,
            target_col,
            df,
            repeats_by_size,
            logger,
        )
        if not supported_sizes:
            continue

        all_scores = _run_methods(
            methods=methods,
            runs_by_size=runs_by_size,
            supported_sizes=supported_sizes,
            args=args,
            target_key=target_key,
            target_col=target_col,
            df=df,
            eval_ids=eval_ids,
            repeats_by_size=repeats_by_size,
            resume_store=resume_store if args.resume else None,
            logger=logger,
        )

        _persist_learning_curve_outputs(target_key, all_scores)
        logger.info("Wrote learning-curve artifacts to %s.", OUTPUTS_DIR / "curves")


def _log_section_header(logger, target_key: str) -> None:
    logger.info("Generating learning curves for target: %s", target_label(target_key))


def _resolve_repeats(sizes: list[int], repeats: list[int]) -> dict[int, int]:
    """Normalize repeats per size (single value broadcasts; list must match sizes)."""
    if not repeats:
        raise ValueError("At least one repeat count must be provided.")
    normalized: dict[int, int] = {}
    if len(repeats) == 1:
        value = int(repeats[0])
        if value <= 0:
            raise ValueError("--repeats values must be positive integers.")
        for size in sizes:
            normalized[int(size)] = value
        return normalized
    if len(repeats) != len(sizes):
        raise ValueError(
            "When providing multiple --repeats values, the count must match the number of --sizes."
        )
    for size, value in zip(sizes, repeats, strict=False):
        if value <= 0:
            raise ValueError("--repeats values must be positive integers.")
        normalized[int(size)] = int(value)
    return normalized


def _prepare_learning_curve_runs(
    args: argparse.Namespace,
    intersection_ids: list[str],
    target_col: str,
    df: pd.DataFrame,
    repeats_by_size: dict[int, int],
    logger,
) -> tuple[dict[int, list], list[int]]:
    bins_by_id = compute_bins_for_ids(intersection_ids, df=df, target_col=target_col)

    runs_by_size, supported_sizes = build_learning_curve_runs(
        ids=intersection_ids,
        bins_by_id=bins_by_id,
        sizes=args.sizes,
        repeats_by_size=repeats_by_size,
        val_fraction=args.val_frac,
        seed=args.seed,
    )

    for size in args.sizes:
        if size not in runs_by_size:
            requested_repeats = repeats_by_size.get(int(size))
            logger.warning(
                "Skipping size=%s: not enough IDs in the intersection to support %d repeats.",
                f"{size:,}",
                requested_repeats if requested_repeats is not None else 0,
            )
    if not supported_sizes:
        logger.warning("No supported training sizes for this target; skipping.")
    return runs_by_size, supported_sizes


def _run_methods(
    *,
    methods: list[str],
    runs_by_size: dict[int, list],
    supported_sizes: list[int],
    args: argparse.Namespace,
    target_key: str,
    target_col: str,
    df: pd.DataFrame,
    eval_ids: list[str],
    repeats_by_size: dict[int, int],
    resume_store: ResumeStore | None,
    logger,
) -> dict[str, dict[int, list[float]]]:
    all_scores: dict[str, dict[int, list[float]]] = {m: {} for m in methods}

    for method in methods:
        logger.info("Running method: %s", method)
        epochs = resolve_epoch_overrides(args, [method])[method]
        adapter = adapter_from_registry(
            method=method,
            target_key=target_key,
            target_col=target_col,
            df_labels=df,
            epochs=epochs,
        )

        for size in supported_sizes:
            repeats_for_size = repeats_by_size.get(int(size), len(runs_by_size.get(size, [])))
            logger.info("Training size %s with %d repeats.", f"{size:,}", repeats_for_size)
            scores = run_learning_curve_runs(
                runs=runs_by_size[size],
                eval_ids=eval_ids,
                seed=args.seed,
                target_key=target_key,
                resume=resume_store,
                adapter=adapter,
            )
            all_scores[method][size] = scores
            mu = float(np.mean(scores))
            sd = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
            logger.info(
                "Completed %s at training size %s: R2 mean=%.4f, std=%.4f.",
                method,
                f"{size:,}",
                mu,
                sd,
            )
    return all_scores


def _persist_learning_curve_outputs(
    target_key: str,
    all_scores: dict[str, dict[int, list[float]]],
) -> None:
    outdir = OUTPUTS_DIR / "curves" / target_key
    write_learning_curve_artifacts(outdir=outdir, target=target_key, all_scores=all_scores)
