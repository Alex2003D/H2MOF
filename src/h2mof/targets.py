"""Canonical target definitions and helpers."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import pandas as pd

ADS_2BAR_COL = "H2_adsorption_2bar"
ADS_100BAR_COL = "H2_adsorption_100bar"
WORKING_CAPACITY_COL = "H2_working_capacity"


@dataclass(frozen=True)
class TargetSpec:
    """Metadata for one supported target."""

    key: str
    column: str
    display_name: str


TARGET_SPECS: dict[str, TargetSpec] = {
    "100bar": TargetSpec(
        key="100bar",
        column=ADS_100BAR_COL,
        display_name="100 bar",
    ),
    "2bar": TargetSpec(
        key="2bar",
        column=ADS_2BAR_COL,
        display_name="2 bar",
    ),
    "wc": TargetSpec(
        key="wc",
        column=WORKING_CAPACITY_COL,
        display_name="Working capacity (100-2 bar)",
    ),
}

TARGET_ORDER: tuple[str, ...] = ("100bar", "2bar", "wc")


def target_spec(target_key: str) -> TargetSpec:
    """Return the target spec for ``target_key``."""

    try:
        return TARGET_SPECS[str(target_key)]
    except KeyError as exc:
        raise ValueError(
            f"Unknown target: {target_key!r}. Allowed: {list(TARGET_SPECS)}"
        ) from exc


def target_col_from_key(target_key: str) -> str:
    """Return the target column for ``target_key``."""

    return target_spec(target_key).column


def target_label(target_key: str) -> str:
    """Return a human-readable label for ``target_key``."""

    return target_spec(target_key).display_name


def ensure_working_capacity_column(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure the derived working-capacity column exists in ``df``."""

    if WORKING_CAPACITY_COL in df.columns:
        return df
    missing = [c for c in (ADS_100BAR_COL, ADS_2BAR_COL) if c not in df.columns]
    if missing:
        raise ValueError(
            "Cannot derive H2_working_capacity; missing source columns: "
            + ", ".join(missing)
        )
    df[WORKING_CAPACITY_COL] = df[ADS_100BAR_COL] - df[ADS_2BAR_COL]
    return df


def ensure_target_columns(df: pd.DataFrame, target_keys: Sequence[str]) -> pd.DataFrame:
    """Ensure all requested target columns are available in ``df``."""

    requested = {str(t) for t in target_keys}
    if "wc" in requested:
        ensure_working_capacity_column(df)

    missing: list[str] = []
    for target_key in requested:
        col = target_col_from_key(target_key)
        if col not in df.columns:
            missing.append(f"{target_key} ({col})")
    if missing:
        raise ValueError("Missing required target columns: " + ", ".join(missing))
    return df


def ordered_unique_targets(targets: Iterable[str]) -> list[str]:
    """Return de-duplicated targets preserving canonical order."""

    requested = set(str(t) for t in targets)
    return [key for key in TARGET_ORDER if key in requested]
