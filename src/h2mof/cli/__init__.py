"""H2MOF CLI entry point and subcommand registration."""

from __future__ import annotations

import argparse

from . import benchmark_all_models, build_hmof_labels, eval_external, make_learning_curves


def main() -> None:
    """Parse args and dispatch to the selected subcommand."""
    parser = argparse.ArgumentParser(prog="h2mof", description="H2MOF CLI")
    subparsers = parser.add_subparsers(dest="cmd", required=True)
    for mod in (benchmark_all_models, make_learning_curves, build_hmof_labels, eval_external):
        mod.add_subparser(subparsers)
    args = parser.parse_args()
    args.func(args)
