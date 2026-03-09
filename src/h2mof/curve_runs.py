"""Learning-curve run construction, execution, and resume helpers."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from .evaluation import regression_metrics
from .io import read_json, write_json
from .methods.registry import REGISTRY
from .workflows import run_method_cycle


@dataclass(frozen=True)
class LearningCurveRun:
    """Specification for one stratified training run."""

    train_ids: list[str]
    internal_val_ids: list[str]
    seed: int


@dataclass
class RunAdapter:
    """Adapter that plugs one registry method into the learning-curve runner."""

    name: str
    label_prefix: str
    tmp_dir: Path
    signature: Callable[
        [list[str], list[str], list[str], int, int], dict[str, Any]
    ]  # (train, internal_val, eval, seed, run_idx)
    train_eval: Callable[[Path, list[str], list[str], list[str], int], float]


def adapter_from_registry(
    method: str,
    target_key: str,
    target_col: str,
    df_labels: pd.DataFrame | None,
    epochs: int | None,
) -> RunAdapter:
    """Create a registry-backed adapter for learning-curve runs."""
    spec = REGISTRY[method]

    def _hashable(xs: list[str]) -> str:
        import hashlib
        import json

        return hashlib.sha1(
            json.dumps(xs, separators=(",", ":"), sort_keys=False).encode()
        ).hexdigest()

    def _signature(
        train_ids: list[str],
        internal_val_ids: list[str],
        eval_ids: list[str],
        run_seed: int,
        run_idx: int,
    ) -> dict[str, Any]:
        method_params: dict[str, Any] = {"method": method, "seed": int(run_seed)}
        if epochs is not None:
            method_params["epochs"] = int(epochs)
        return {
            "target_col": target_col,
            "train_ids_sha1": _hashable(train_ids),
            "internal_val_ids_sha1": _hashable(internal_val_ids),
            "eval_ids_sha1": _hashable(eval_ids),
            "method_params": method_params,
            "run_index": int(run_idx),
        }

    def train_eval(
        run_dir: Path,
        tr_ids: list[str],
        internal_val_ids: list[str],
        eval_ids: list[str],
        run_seed: int,
    ) -> float:
        _ids, y_true, y_pred = run_method_cycle(
            method=method,
            target_key=target_key,
            target_col=target_col,
            seed=int(run_seed),
            epochs=int(epochs or 0),
            df_labels=df_labels,
            outdir=run_dir / "results",
            train_ids=tr_ids,
            val_ids=internal_val_ids,
            eval_ids=eval_ids,
        )
        r2 = regression_metrics(y_true.ravel(), y_pred.ravel())["r2"]
        return float(r2)

    return RunAdapter(
        name=spec.name,
        label_prefix=target_key,
        tmp_dir=spec.tmp_dir,
        signature=_signature,
        train_eval=train_eval,
    )


def compute_bins_for_ids(
    ids: list[str], df: pd.DataFrame, target_col: str, n_bins: int = 10
) -> dict[str, int]:
    """Assign quantile-bin indices (0-based) by target value for the given IDs."""
    y = df.loc[ids, target_col]
    n_unique = int(y.nunique(dropna=True))
    if n_unique < 2:
        raise ValueError("Need at least two distinct target values to stratify.")
    q = min(n_bins, n_unique)
    codes = pd.Categorical(pd.qcut(y, q=q, duplicates="drop")).codes.astype(int)
    return {mid: int(code) for mid, code in zip(ids, codes, strict=False)}


def _y_bins(ids: list[str], bins_by_id: dict[str, int]) -> np.ndarray:
    """Vectorized helper to obtain bin labels for a list of IDs."""
    return np.fromiter((bins_by_id[i] for i in ids), dtype=int, count=len(ids))


def _stratified_sample(
    ids: list[str], bins_by_id: dict[str, int], n: int, seed: int
) -> list[str]:
    """Sample `n` IDs without replacement, using stratification when feasible."""
    if n >= len(ids):
        return list(ids)
    try:
        y = _y_bins(ids, bins_by_id)
        sss = StratifiedShuffleSplit(n_splits=1, train_size=n, random_state=seed)
        idx_tr, _ = next(sss.split(np.zeros(len(y)), y))
        return [ids[i] for i in idx_tr]
    except ValueError:
        rng = np.random.default_rng(seed)
        take = rng.choice(len(ids), size=n, replace=False)
        return [ids[i] for i in take]


def _train_val_split(
    ids: list[str],
    bins_by_id: dict[str, int],
    target_train_size: int,
    val_frac: float,
    seed: int,
) -> tuple[list[str], list[str]]:
    """Split IDs into train/internal-val sets, stratified when possible."""
    if not ids:
        return [], []

    if not (0.0 < val_frac < 1.0):
        selected = _stratified_sample(ids, bins_by_id, target_train_size, seed)
        return selected, []

    n = len(ids)
    n_train = min(max(1, target_train_size), n - 1)
    if n_train <= 0:
        raise ValueError("Not enough IDs to create a train/validation split.")

    try:
        y = _y_bins(ids, bins_by_id)
        sss = StratifiedShuffleSplit(n_splits=1, train_size=n_train, random_state=seed)
        idx_tr, idx_va = next(sss.split(np.zeros(len(y)), y))
        tr = [ids[i] for i in idx_tr]
        va = [ids[i] for i in idx_va]
        return tr, va
    except ValueError:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        tr_idx = sorted(perm[:n_train])
        va_idx = sorted(perm[n_train:])
        return [ids[i] for i in tr_idx], [ids[i] for i in va_idx]


def _required_capacity(train_size_after_val: int, val_frac: float) -> int:
    """Number of items needed before a val split to end with `train_size_after_val`."""
    if 0.0 < val_frac < 1.0:
        return math.ceil(train_size_after_val / (1.0 - val_frac))
    return int(train_size_after_val)


def build_learning_curve_runs(
    ids: list[str],
    bins_by_id: dict[str, int],
    sizes: list[int],
    repeats_by_size: dict[int, int],
    val_fraction: float,
    seed: int,
) -> tuple[dict[int, list[LearningCurveRun]], list[int]]:
    """Build repeated stratified train/internal-val runs for requested sizes."""
    runs_by_size: dict[int, list[LearningCurveRun]] = {}
    rng_seed = int(seed)
    pool_size = len(ids)

    for size in sizes:
        if size <= 0:
            continue
        repeats = int(repeats_by_size.get(int(size), 0))
        if repeats <= 0:
            continue
        req_cap = _required_capacity(size, val_fraction)
        if req_cap > pool_size:
            continue

        runs_for_size: list[LearningCurveRun] = []
        for repeat_idx in range(1, repeats + 1):
            run_seed = rng_seed + repeat_idx + size * 1_000
            sampled_pool = _stratified_sample(ids, bins_by_id, req_cap, run_seed)
            train_ids, internal_val_ids = _train_val_split(
                sampled_pool,
                bins_by_id,
                target_train_size=size,
                val_frac=val_fraction,
                seed=run_seed + 1,
            )
            if len(train_ids) > size:
                train_ids = _stratified_sample(train_ids, bins_by_id, size, run_seed + 2)
            elif len(train_ids) < size:
                continue
            runs_for_size.append(
                LearningCurveRun(
                    train_ids=list(train_ids),
                    internal_val_ids=list(internal_val_ids),
                    seed=run_seed,
                )
            )
        if len(runs_for_size) == repeats:
            runs_by_size[size] = runs_for_size

    supported_sizes = [s for s in sizes if s in runs_by_size]
    return runs_by_size, supported_sizes


def run_learning_curve_runs(
    runs: list[LearningCurveRun],
    eval_ids: list[str],
    seed: int,
    target_key: str,
    resume,
    adapter: RunAdapter,
) -> list[float]:
    """Run learning-curve training/eval cycles with optional resume."""
    scores: list[float] = []
    adapter.tmp_dir.mkdir(parents=True, exist_ok=True)
    for idx, run in enumerate(runs, start=1):
        run_seed = run.seed if run.seed is not None else seed + idx
        label = f"{adapter.label_prefix}_size{len(run.train_ids)}_run{idx}"
        sig = adapter.signature(run.train_ids, run.internal_val_ids, eval_ids, run_seed, idx)
        cached = (
            resume.get_if_match(target_key, adapter.name, len(run.train_ids), idx, sig)
            if resume
            else None
        )
        if cached is not None:
            scores.append(float(cached))
            continue
        run_dir = adapter.tmp_dir / label
        run_dir.mkdir(parents=True, exist_ok=True)
        r2 = adapter.train_eval(run_dir, run.train_ids, run.internal_val_ids, eval_ids, run_seed)
        scores.append(float(r2))
        if resume:
            resume.record(target_key, adapter.name, len(run.train_ids), idx, sig, float(r2))
    return scores


class ResumeStore:
    """JSON-backed store for per-run learning-curve results (for safe resume)."""

    def __init__(self, resume_dir: Path | None):
        self.enabled = resume_dir is not None
        self.path = (resume_dir / "learning_curves_state.json") if resume_dir else None
        self.state: dict[str, Any] = {}
        if self.enabled and resume_dir is not None:
            resume_dir.mkdir(parents=True, exist_ok=True)
        if self.enabled and self.path and self.path.exists():
            try:
                self.state = read_json(self.path)
            except Exception:
                self.state = {}

    def _node(self, target_key: str, method: str, size: int) -> dict[str, Any]:
        p = str(target_key)
        s = str(int(size))
        self.state.setdefault(p, {}).setdefault(method, {}).setdefault(s, {})
        return self.state[p][method][s]

    def get_if_match(
        self,
        target_key: str,
        method: str,
        size: int,
        run_idx: int,
        signature: dict[str, Any],
    ) -> float | None:
        """Return cached R² if the stored signature matches; else None."""
        if not self.enabled:
            return None
        rec = self._node(target_key, method, size).get(str(int(run_idx)))
        if not rec:
            return None
        if rec.get("signature") == signature and isinstance(rec.get("r2"), (int, float)):
            return float(rec["r2"])
        return None

    def record(
        self,
        target_key: str,
        method: str,
        size: int,
        run_idx: int,
        signature: dict[str, Any],
        r2: float,
    ) -> None:
        """Persist R² and signature for a specific run when enabled."""
        if not self.enabled or not self.path:
            return
        node = self._node(target_key, method, size)
        node[str(int(run_idx))] = {"signature": signature, "r2": float(r2)}
        write_json(self.path, self.state, atomic=True)
