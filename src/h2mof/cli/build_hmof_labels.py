"""Build a 77 K hydrogen labels CSV from per-MOF JSON files."""

from __future__ import annotations

import argparse
import json
import numbers
from pathlib import Path
from typing import Any

import pandas as pd

from h2mof.logging import get_logger
from h2mof.paths import ROOT

DEFAULT_INPUT_DIR = ROOT / "hmof_json"
DEFAULT_OUTPUT_CSV = ROOT / "hmof_data.csv"
TARGET_TEMP = 77.0
ADSORBATE_NAME = "hydrogen"
ADSORBATE_FORMULA = "H2"

logger = get_logger("build_hmof_labels")


def _add_io_args(p: argparse.ArgumentParser) -> None:
    """Add --input-dir and --output-csv to a parser."""
    p.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    p.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)


def _h2_isotherm_at_77k(isotherms: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    """Return the 77 K hydrogen isotherm from a list, or None if not found."""
    for iso in isotherms or []:
        if pd.to_numeric(iso.get("temperature"), errors="coerce") != TARGET_TEMP:
            continue
        adsorbates = iso.get("adsorbates", [])
        if any(
            str(a.get("name", "")).strip().lower() == ADSORBATE_NAME
            or str(a.get("formula", "")).strip() == ADSORBATE_FORMULA
            for a in adsorbates
        ):
            return iso
    return None


def parse_json_file(filepath: Path) -> list[dict[str, Any]]:
    """Extract one row per 77 K hydrogen pressure point from a JSON file."""
    with open(filepath) as f:
        data = json.load(f)

    common = {
        "MOF_name": data.get("name"),
        "pld": data.get("pld"),
        "lcd": data.get("lcd"),
        "void_fraction": data.get("void_fraction"),
        "surface_area_m2g": data.get("surface_area_m2g"),
        "surface_area_m2cm3": data.get("surface_area_m2cm3"),
    }

    iso = _h2_isotherm_at_77k(data.get("isotherms"))
    if not iso:
        return []

    return [
        {
            **common,
            "temperature": TARGET_TEMP,
            "pressure": point.get("pressure"),
            "h2_adsorption": point.get("total_adsorption"),
        }
        for point in iso.get("isotherm_data", [])
    ]


def create_final_df(all_rows: list[dict[str, Any]]) -> pd.DataFrame | None:
    """Pivot long rows into a MOF-indexed wide adsorption table."""
    if not all_rows:
        return None

    df = pd.DataFrame(all_rows)

    temp = pd.to_numeric(df["temperature"], errors="coerce")
    df = df[temp == TARGET_TEMP].copy()

    df["pressure"] = pd.to_numeric(df["pressure"], errors="coerce")
    df = df[pd.notna(df["pressure"])].copy()

    descriptor_cols = [
        "MOF_name",
        "void_fraction",
        "surface_area_m2cm3",
        "surface_area_m2g",
        "pld",
        "lcd",
    ]

    wide = df.pivot_table(
        index=descriptor_cols, columns="pressure", values="h2_adsorption", aggfunc="first"
    ).reset_index()

    pressure_cols = [c for c in wide.columns if isinstance(c, numbers.Number)]
    wide = wide[descriptor_cols + sorted(pressure_cols)]

    new_columns = [
        (f"H2_adsorption_{c:g}bar" if isinstance(c, int | float) else c) for c in wide.columns
    ]
    wide.columns = new_columns
    wide.columns.name = None

    mof_num = pd.to_numeric(wide["MOF_name"].str.extract(r"(\d+)")[0], errors="coerce")
    wide = (
        wide.assign(_mof_num=mof_num).sort_values(["_mof_num", "MOF_name"]).drop(columns="_mof_num")
    )

    return wide.set_index("MOF_name")


def add_subparser(sp: argparse.ArgumentParser) -> None:
    """Register the ``labels`` subcommand on a parent ArgumentParser."""
    sub = sp.add_parser(
        "labels",
        help="Build labels CSV from 77 K H2 JSON isotherms",
        description=(
            "Parse per-MOF JSON files under --input-dir and write a labels table "
            "with descriptors and H2 adsorption targets (default output: hmof_data.csv)."
        ),
    )
    _add_io_args(sub)
    sub.set_defaults(func=_run_from_args)


def _run_from_args(args: argparse.Namespace) -> None:
    """Build the labels CSV from 77 K H2 isotherms under --input-dir."""

    input_dir: Path = args.input_dir
    output_csv: Path = args.output_csv

    logger.info("Starting label extraction from %s.", input_dir)

    json_files = sorted(list(input_dir.glob("hMOF-*.json")) + list(input_dir.glob("tobmof-*.json")))
    if not json_files:
        logger.error("No JSON files found in %s.", input_dir)
        return

    all_rows: list[dict[str, Any]] = [row for fp in json_files for row in parse_json_file(fp)]

    final_df = create_final_df(all_rows)
    if final_df is None or final_df.empty:
        logger.warning("No valid data was extracted; the output CSV was not created.")
        return

    final_df.to_csv(output_csv)

    logger.info("Finished label extraction.")
    logger.info("Wrote labels CSV: %s", output_csv)
    logger.info("Final dataframe shape: %s", final_df.shape)
    logger.debug("Final dataframe columns: %s", list(final_df.columns))
    logger.debug("Dataframe preview:\n%s", final_df.head())
