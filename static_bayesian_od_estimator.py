#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Static Bayesian OD estimator for Line 510 per-pattern inputs.

Purpose
-------
Estimation workflow

1. Estimate passenger OD separately for each pattern_id using that pattern's
   fixed stop sequence and observed boarding/alighting constraints.
2. Map each pattern-level OD result to the unified 21-station directed OD space.
3. Aggregate results by pattern, by run, and by user-defined departure-time periods.

Important method boundary
-------------------------
This is a STATIC Bayesian estimator. It does not model continuous temporal variation
with a Gaussian Process. Departure time is retained for post-estimation aggregation.

For each pattern and each origin stop i, passengers boarding at i are assumed to choose
downstream destinations according to a pattern-specific probability vector p_i. The
probability vector is shared by all runs in the pattern.

Model
-----
For each run t and origin i:

    x_t[i, downstream destinations] ~ Multinomial(boarding_t[i], p_i)

subject to the exact observed alighting constraints:

    sum_i x_t[i,j] = alighting_t[j]

The sampler alternates:

1. Sample feasible OD matrices X_t with corrected symmetric unit-cycle
   Metropolis-Hastings moves, preserving all row and column margins exactly.
2. Sample p_i from its conjugate Dirichlet posterior, using accumulated OD counts.

Version 2 corrections:
- Includes the multinomial allocation factorial terms in the MH likelihood ratio.
- Uses a symmetric unit-cycle proposal; infeasible selections are self-loops.
- Uses an incremental four-cell likelihood ratio and Numba-compiled sweeps.

This is a practical static Bayesian implementation for low-frequency patterns. It
keeps the core boarding/alighting constraint logic needed for Line 510 OD inference.

Outputs
-------
For each estimated pattern:
- pattern_od_summary.csv
- run_od_mean.csv
- pattern_od_posterior_samples.npy
- diagnostics.json

Global outputs:
- global_od_summary.csv
- global_od_by_time_period.csv
- global_od_by_pattern.csv
- global_run_od_mean.csv
- run_manifest.csv
- estimator_manifest.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple, Optional

import numpy as np

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):
        def wrapper(fn):
            return fn
        return wrapper

# Default paths are portable: place the input ZIP in the same folder as this script.
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_PACKAGE = SCRIPT_DIR / "line510_static_bayesian_od_by_pattern_inputs.zip"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "line510_static_od_results"


# -----------------------------
# IO helpers
# -----------------------------

def read_csv(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, fieldnames: List[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def maybe_extract_package(input_package: Path, work_dir: Path) -> Path:
    """
    Accept either:
    - a directory containing pattern_model_manifest.csv and pattern_inputs/
    - a ZIP created by the previous input-preparation step
    """
    input_package = input_package.resolve()
    if input_package.is_dir():
        return input_package

    if not input_package.exists():
        raise FileNotFoundError(input_package)

    if input_package.suffix.lower() != ".zip":
        raise ValueError(f"input_package must be a directory or .zip: {input_package}")

    extract_dir = work_dir / "extracted_input_package"
    if extract_dir.exists():
        import shutil
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True)

    with zipfile.ZipFile(input_package, "r") as zf:
        zf.extractall(extract_dir)

    # ZIP may contain a top-level folder.
    candidates = [extract_dir]
    candidates.extend([p for p in extract_dir.iterdir() if p.is_dir()])
    for cand in candidates:
        if (cand / "pattern_model_manifest.csv").exists() and (cand / "pattern_inputs").exists():
            return cand

    raise FileNotFoundError("Could not locate pattern_model_manifest.csv and pattern_inputs/ in ZIP.")


def parse_time_periods(spec: str) -> List[Tuple[str, float, float]]:
    """
    Parses e.g.:
        morning=5-9,midday=9-15,afternoon=15-19,evening=19-24

    Allows wrap-around, e.g.:
        night=22-5
    """
    periods = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" not in chunk or "-" not in chunk:
            raise ValueError(f"Invalid time period spec: {chunk}")
        name, rng = chunk.split("=", 1)
        start_s, end_s = rng.split("-", 1)
        name = name.strip()
        start = float(start_s)
        end = float(end_s)
        if not name:
            raise ValueError(f"Empty period name in: {chunk}")
        if not (0 <= start <= 24 and 0 <= end <= 24):
            raise ValueError(f"Time period bounds must be within [0,24]: {chunk}")
        periods.append((name, start, end))
    if not periods:
        raise ValueError("No valid time periods.")
    return periods


def assign_time_period(hour: float, periods: List[Tuple[str, float, float]]) -> str:
    for name, start, end in periods:
        if start <= end:
            if start <= hour < end:
                return name
        else:
            if hour >= start or hour < end:
                return name
    return "unassigned"


# -----------------------------
# Data structures
# -----------------------------

@dataclass
class PatternData:
    pattern_id: str
    stops: List[str]
    stop_positions: List[int]
    run_ids: List[str]
    run_meta: List[dict]
    boarding: np.ndarray  # shape T x S
    alighting: np.ndarray # shape T x S
    od_cells: List[Tuple[int, int]]       # pattern positions, 0-based i<j
    global_od_ids: List[str]
    origin_stops: List[str]
    destination_stops: List[str]


def load_pattern_data(package_dir: Path, pattern_id: str) -> PatternData:
    pdir = package_dir / "pattern_inputs" / pattern_id
    if not pdir.exists():
        raise FileNotFoundError(pdir)

    stations = read_csv(pdir / "stations.csv")
    stations.sort(key=lambda r: int(r["stop_position"]))
    stops = [r["stop_name"] for r in stations]
    stop_positions = [int(r["stop_position"]) for r in stations]
    pos_to_idx = {int(r["stop_position"]): idx for idx, r in enumerate(stations)}
    S = len(stops)

    od_rows = read_csv(pdir / "allowed_od_cells.csv")
    od_rows.sort(key=lambda r: int(r["pattern_od_cell_index"]))
    od_cells = []
    global_od_ids = []
    origin_stops = []
    destination_stops = []
    for r in od_rows:
        oi = pos_to_idx[int(r["origin_position"])]
        dj = pos_to_idx[int(r["destination_position"])]
        if not oi < dj:
            raise ValueError(f"Invalid OD cell for {pattern_id}: {r}")
        od_cells.append((oi, dj))
        global_od_ids.append(r["global_od_id"])
        origin_stops.append(r["origin_stop"])
        destination_stops.append(r["destination_stop"])

    meta = read_csv(pdir / "run_metadata.csv")
    meta.sort(key=lambda r: int(r["pattern_trip_index"]))
    run_ids = [r["run_id"] for r in meta]
    T = len(run_ids)
    run_index = {rid: idx for idx, rid in enumerate(run_ids)}

    b = np.zeros((T, S), dtype=np.int64)
    a = np.zeros((T, S), dtype=np.int64)

    counts = read_csv(pdir / "counts_long.csv")
    for r in counts:
        t = run_index[r["run_id"]]
        s = pos_to_idx[int(r["stop_position"])]
        b[t, s] = int(float(r["boarding"]))
        a[t, s] = int(float(r["alighting"]))

    if not np.all(b.sum(axis=1) == a.sum(axis=1)):
        bad = np.where(b.sum(axis=1) != a.sum(axis=1))[0][:5]
        raise ValueError(f"{pattern_id}: run boarding/alighting imbalance, examples index {bad.tolist()}")

    return PatternData(
        pattern_id=pattern_id,
        stops=stops,
        stop_positions=stop_positions,
        run_ids=run_ids,
        run_meta=meta,
        boarding=b,
        alighting=a,
        od_cells=od_cells,
        global_od_ids=global_od_ids,
        origin_stops=origin_stops,
        destination_stops=destination_stops,
    )


# -----------------------------
# Feasible OD construction and checks
# -----------------------------

def greedy_feasible_od(boarding: np.ndarray, alighting: np.ndarray) -> np.ndarray:
    """
    Constructs one feasible upper-triangular OD matrix using FIFO-like allocation.

    For each destination j, allocate its alighting passengers from currently onboard
    upstream origins, earliest origins first. This is not a behavioural assumption for
    the final estimator; it only provides a feasible starting state for MCMC.

    Raises if no feasible OD exists.
    """
    b = boarding.astype(np.int64).copy()
    a = alighting.astype(np.int64).copy()
    S = len(b)
    X = np.zeros((S, S), dtype=np.int64)
    onboard_by_origin = np.zeros(S, dtype=np.int64)

    for j in range(S):
        # Passengers boarding at j cannot alight at j; they become available after alighting.
        need = int(a[j])
        for i in range(j):
            if need <= 0:
                break
            take = min(int(onboard_by_origin[i]), need)
            if take:
                X[i, j] += take
                onboard_by_origin[i] -= take
                need -= take
        if need != 0:
            raise ValueError(f"Infeasible margins: alighting at stop {j} exceeds onboard passengers by {need}.")
        onboard_by_origin[j] += int(b[j])

    if int(onboard_by_origin.sum()) != 0:
        raise ValueError(f"Infeasible margins: passengers remain onboard after final stop: {onboard_by_origin.sum()}")

    return X


def check_margins(X: np.ndarray, boarding: np.ndarray, alighting: np.ndarray, strict: bool = True) -> bool:
    row_ok = np.array_equal(X.sum(axis=1), boarding)
    col_ok = np.array_equal(X.sum(axis=0), alighting)
    tri_ok = np.all(np.tril(X) == 0)
    nonneg_ok = np.all(X >= 0)
    ok = row_ok and col_ok and tri_ok and nonneg_ok
    if strict and not ok:
        raise AssertionError(
            f"OD margin check failed: row={row_ok}, col={col_ok}, tri={tri_ok}, nonneg={nonneg_ok}"
        )
    return ok


# -----------------------------
# Static Bayesian sampler
# -----------------------------

def origin_destination_slices(S: int) -> Dict[int, np.ndarray]:
    """Returns downstream destination indices for each origin i."""
    return {i: np.arange(i + 1, S, dtype=np.int64) for i in range(S - 1)}


def initialize_prob_matrix(S: int) -> np.ndarray:
    """Uniform destination probabilities for each origin stop."""
    probs = np.zeros((S, S), dtype=np.float64)
    for i in range(S - 1):
        probs[i, i + 1:S] = 1.0 / (S - i - 1)
    return probs


def sample_prob_matrix_from_dirichlet(
    X_runs: np.ndarray,
    S: int,
    alpha: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Conditional posterior update for the static destination probabilities:
        p_i | X ~ Dirichlet(alpha + sum_t X_t[i, downstream])
    """
    total_counts = X_runs.sum(axis=0)
    probs = np.zeros((S, S), dtype=np.float64)
    for i in range(S - 1):
        probs[i, i + 1:S] = rng.dirichlet(
            total_counts[i, i + 1:S].astype(np.float64) + alpha
        )
    return probs


def build_cycle_quadruples(S: int) -> np.ndarray:
    """
    All ordered station quadruples i1 < i2 < j1 < j2. Each creates a valid
    upper-triangular 2x2 margin-preserving unit cycle move.
    """
    quads = []
    for i1 in range(S):
        for i2 in range(i1 + 1, S):
            for j1 in range(i2 + 1, S):
                for j2 in range(j1 + 1, S):
                    quads.append((i1, i2, j1, j2))
    return np.asarray(quads, dtype=np.int64)


@njit(cache=True)
def _seed_compiled_rng(seed: int) -> None:
    np.random.seed(seed)


@njit(cache=True)
def mh_unit_cycle_sweep(
    X_runs: np.ndarray,
    logp: np.ndarray,
    quads: np.ndarray,
    mh_steps_per_run: int,
) -> Tuple[int, int, int]:
    """
    Fast exact MH sweep conditional on destination probabilities.

    Proposal correction relative to the previous version:
    - Select one quadruple uniformly and one direction uniformly.
    - Use a unit move only; infeasible selections are self-loops.
    - This proposal is symmetric, so the Hastings ratio is the likelihood ratio.

    Likelihood correction relative to the previous version:
    - Includes the multinomial factorial terms, which vary across feasible OD tables.

    For direction +:
        +1 at (i1,j1), (i2,j2)
        -1 at (i1,j2), (i2,j1)
    """
    T = X_runs.shape[0]
    Q = quads.shape[0]
    attempted = 0
    feasible = 0
    accepted = 0

    for t in range(T):
        for _ in range(mh_steps_per_run):
            attempted += 1
            q = np.random.randint(0, Q)
            i1, i2, j1, j2 = quads[q, 0], quads[q, 1], quads[q, 2], quads[q, 3]

            if np.random.random() < 0.5:
                # Add diagonal pair; subtract off-diagonal pair.
                a = X_runs[t, i1, j1]
                b = X_runs[t, i2, j2]
                c = X_runs[t, i1, j2]
                d = X_runs[t, i2, j1]
                if c <= 0 or d <= 0:
                    continue
                feasible += 1
                delta = (
                    logp[i1, j1] + logp[i2, j2]
                    - logp[i1, j2] - logp[i2, j1]
                    + np.log(c) + np.log(d)
                    - np.log(a + 1.0) - np.log(b + 1.0)
                )
                if delta >= 0.0 or np.log(np.random.random()) < delta:
                    X_runs[t, i1, j1] += 1
                    X_runs[t, i2, j2] += 1
                    X_runs[t, i1, j2] -= 1
                    X_runs[t, i2, j1] -= 1
                    accepted += 1
            else:
                # Subtract diagonal pair; add off-diagonal pair.
                a = X_runs[t, i1, j1]
                b = X_runs[t, i2, j2]
                c = X_runs[t, i1, j2]
                d = X_runs[t, i2, j1]
                if a <= 0 or b <= 0:
                    continue
                feasible += 1
                delta = (
                    - logp[i1, j1] - logp[i2, j2]
                    + logp[i1, j2] + logp[i2, j1]
                    + np.log(a) + np.log(b)
                    - np.log(c + 1.0) - np.log(d + 1.0)
                )
                if delta >= 0.0 or np.log(np.random.random()) < delta:
                    X_runs[t, i1, j1] -= 1
                    X_runs[t, i2, j2] -= 1
                    X_runs[t, i1, j2] += 1
                    X_runs[t, i2, j1] += 1
                    accepted += 1

    return accepted, feasible, attempted


def flatten_pattern_od(X: np.ndarray, od_cells: List[Tuple[int, int]]) -> np.ndarray:
    return np.array([X[i, j] for i, j in od_cells], dtype=float)


def estimate_pattern_static(
    data: PatternData,
    iterations: int,
    burn_in: int,
    thin: int,
    alpha: float,
    mh_steps_per_run: int,
    seed: int,
    output_dir: Path,
    save_samples: bool = True,
    verbose: bool = True,
) -> dict:
    """
    Runs the corrected and accelerated static Bayesian OD sampler for one pattern.

    This is a static adaptation for the Line 510 application, not the temporal-GP
    main model of Chen et al.
    """
    if not NUMBA_AVAILABLE:
        raise ImportError(
            "Formal estimation requires numba for feasible runtime. "
            "Install dependencies with: pip install -r requirements.txt"
        )
    if burn_in >= iterations:
        raise ValueError("burn_in must be smaller than iterations")
    if thin <= 0:
        raise ValueError("thin must be positive")

    rng = np.random.default_rng(seed)
    _seed_compiled_rng(seed + 17)
    T, S = data.boarding.shape
    K = len(data.od_cells)

    # Initial feasible matrices.
    X_runs = np.zeros((T, S, S), dtype=np.int64)
    for t in range(T):
        X_runs[t] = greedy_feasible_od(data.boarding[t], data.alighting[t])
        check_margins(X_runs[t], data.boarding[t], data.alighting[t])

    probs = initialize_prob_matrix(S)
    quads = build_cycle_quadruples(S)
    origin_idx = np.asarray([i for i, _ in data.od_cells], dtype=np.int64)
    dest_idx = np.asarray([j for _, j in data.od_cells], dtype=np.int64)

    saved_pattern_samples = []
    run_sum = np.zeros((T, K), dtype=np.float64)
    run_sum_sq = np.zeros((T, K), dtype=np.float64)
    pattern_sum = np.zeros(K, dtype=np.float64)
    pattern_sum_sq = np.zeros(K, dtype=np.float64)

    n_saved = 0
    total_accepted = 0
    total_feasible = 0
    total_attempted = 0
    t0 = time.time()

    for it in range(1, iterations + 1):
        logp = np.zeros_like(probs)
        mask = probs > 0
        logp[mask] = np.log(probs[mask])

        accepted, feasible, attempted = mh_unit_cycle_sweep(
            X_runs, logp, quads, mh_steps_per_run
        )
        total_accepted += int(accepted)
        total_feasible += int(feasible)
        total_attempted += int(attempted)

        probs = sample_prob_matrix_from_dirichlet(X_runs, S, alpha, rng)

        if it > burn_in and ((it - burn_in) % thin == 0):
            run_flat = X_runs[:, origin_idx, dest_idx].astype(np.float64)
            pat_flat = run_flat.sum(axis=0)
            run_sum += run_flat
            run_sum_sq += run_flat ** 2
            pattern_sum += pat_flat
            pattern_sum_sq += pat_flat ** 2
            if save_samples:
                saved_pattern_samples.append(pat_flat.astype(np.float32))
            n_saved += 1

        if verbose and (it == 1 or it % max(1, iterations // 10) == 0):
            elapsed = time.time() - t0
            acc_feasible = total_accepted / total_feasible if total_feasible else 0.0
            feasible_rate = total_feasible / total_attempted if total_attempted else 0.0
            print(
                f"[{data.pattern_id}] iter={it}/{iterations}, saved={n_saved}, "
                f"feasible proposal rate={feasible_rate:.4f}, "
                f"acceptance|feasible={acc_feasible:.3f}, elapsed={elapsed:.1f}s",
                flush=True,
            )

    if n_saved == 0:
        raise RuntimeError("No posterior samples saved; adjust burn_in/thin/iterations.")

    # Final safety check: current state still exactly respects all observed margins.
    for t in range(T):
        check_margins(X_runs[t], data.boarding[t], data.alighting[t])

    run_mean = run_sum / n_saved
    run_var = np.maximum(run_sum_sq / n_saved - run_mean ** 2, 0)
    run_sd = np.sqrt(run_var)
    pattern_mean = pattern_sum / n_saved
    pattern_var = np.maximum(pattern_sum_sq / n_saved - pattern_mean ** 2, 0)
    pattern_sd = np.sqrt(pattern_var)

    if save_samples:
        pattern_samples = np.vstack(saved_pattern_samples)
        lower = np.quantile(pattern_samples, 0.025, axis=0)
        upper = np.quantile(pattern_samples, 0.975, axis=0)
    else:
        pattern_samples = None
        lower = np.maximum(pattern_mean - 1.96 * pattern_sd, 0)
        upper = pattern_mean + 1.96 * pattern_sd

    pdir = output_dir / "pattern_results" / data.pattern_id
    pdir.mkdir(parents=True, exist_ok=True)

    pattern_rows = []
    for k, (i, j) in enumerate(data.od_cells):
        pattern_rows.append({
            "pattern_id": data.pattern_id,
            "pattern_od_cell_index": k + 1,
            "global_od_id": data.global_od_ids[k],
            "origin_stop": data.origin_stops[k],
            "destination_stop": data.destination_stops[k],
            "posterior_mean_passengers": round(float(pattern_mean[k]), 6),
            "posterior_sd": round(float(pattern_sd[k]), 6),
            "credible_lower_2_5": round(float(lower[k]), 6),
            "credible_upper_97_5": round(float(upper[k]), 6),
            "posterior_samples_saved": n_saved,
        })
    write_csv(
        pdir / "pattern_od_summary.csv",
        [
            "pattern_id", "pattern_od_cell_index", "global_od_id",
            "origin_stop", "destination_stop",
            "posterior_mean_passengers", "posterior_sd",
            "credible_lower_2_5", "credible_upper_97_5",
            "posterior_samples_saved",
        ],
        pattern_rows,
    )

    run_rows = []
    for t, meta in enumerate(data.run_meta):
        for k, (_i, _j) in enumerate(data.od_cells):
            run_rows.append({
                "run_id": data.run_ids[t],
                "pattern_id": data.pattern_id,
                "pattern_trip_index": meta.get("pattern_trip_index", t + 1),
                "service_date": meta.get("service_date", ""),
                "departure_datetime": meta.get("departure_datetime", ""),
                "departure_hour_decimal": meta.get("departure_hour_decimal", ""),
                "source_time_period": meta.get("source_time_period", meta.get("time_period", "")),
                "global_od_id": data.global_od_ids[k],
                "origin_stop": data.origin_stops[k],
                "destination_stop": data.destination_stops[k],
                "posterior_mean_passengers": round(float(run_mean[t, k]), 6),
                "posterior_sd": round(float(run_sd[t, k]), 6),
            })
    write_csv(
        pdir / "run_od_mean.csv",
        [
            "run_id", "pattern_id", "pattern_trip_index", "service_date",
            "departure_datetime", "departure_hour_decimal", "source_time_period",
            "global_od_id", "origin_stop", "destination_stop",
            "posterior_mean_passengers", "posterior_sd",
        ],
        run_rows,
    )

    if save_samples and pattern_samples is not None:
        np.save(pdir / "pattern_od_posterior_samples.npy", pattern_samples)

    diagnostics = {
        "pattern_id": data.pattern_id,
        "runs": T,
        "stops": S,
        "candidate_od_cells": K,
        "cycle_quadruples": int(quads.shape[0]),
        "total_passengers": int(data.boarding.sum()),
        "iterations": iterations,
        "burn_in": burn_in,
        "thin": thin,
        "posterior_samples_saved": n_saved,
        "alpha": alpha,
        "mh_steps_per_run": mh_steps_per_run,
        "mh_attempted_unit_moves": int(total_attempted),
        "mh_feasible_unit_moves": int(total_feasible),
        "mh_accepted_unit_moves": int(total_accepted),
        "mh_feasible_proposal_rate": float(total_feasible / total_attempted) if total_attempted else None,
        "mh_acceptance_rate_given_feasible": float(total_accepted / total_feasible) if total_feasible else None,
        "elapsed_seconds": round(time.time() - t0, 3),
        "numba_acceleration": True,
        "method": "corrected accelerated static Bayesian per-pattern OD; no temporal GP",
        "corrections_vs_v1": [
            "symmetric unit 2x2 cycle proposal with infeasible selections treated as self-loops",
            "full multinomial likelihood ratio including allocation factorial terms",
            "incremental four-cell likelihood ratio",
            "Numba-compiled MH sweep",
        ],
    }
    (pdir / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "diagnostics": diagnostics,
        "pattern_rows": pattern_rows,
        "run_rows": run_rows,
    }


# -----------------------------
# Global aggregation
# -----------------------------

def aggregate_global_outputs(output_dir: Path, time_periods: List[Tuple[str, float, float]]) -> None:
    pattern_result_dir = output_dir / "pattern_results"
    if not pattern_result_dir.exists():
        raise FileNotFoundError(pattern_result_dir)

    global_od = defaultdict(lambda: {
        "posterior_mean_passengers": 0.0,
        "posterior_variance_sum": 0.0,
        "origin_stop": "",
        "destination_stop": "",
        "patterns_contributing": set(),
    })

    by_pattern = []
    run_manifest = []
    global_run_rows = []
    time_agg = defaultdict(lambda: {
        "posterior_mean_passengers": 0.0,
        "posterior_variance_sum": 0.0,
        "origin_stop": "",
        "destination_stop": "",
        "run_count_cells": 0,
    })

    for pdir in sorted(pattern_result_dir.iterdir()):
        if not pdir.is_dir():
            continue
        pid = pdir.name
        pat_file = pdir / "pattern_od_summary.csv"
        run_file = pdir / "run_od_mean.csv"
        diag_file = pdir / "diagnostics.json"
        if not pat_file.exists() or not run_file.exists():
            continue

        for r in read_csv(pat_file):
            key = r["global_od_id"]
            mu = float(r["posterior_mean_passengers"])
            sd = float(r["posterior_sd"])
            global_od[key]["posterior_mean_passengers"] += mu
            global_od[key]["posterior_variance_sum"] += sd ** 2
            global_od[key]["origin_stop"] = r["origin_stop"]
            global_od[key]["destination_stop"] = r["destination_stop"]
            global_od[key]["patterns_contributing"].add(pid)

            by_pattern.append({
                "pattern_id": pid,
                "global_od_id": key,
                "origin_stop": r["origin_stop"],
                "destination_stop": r["destination_stop"],
                "posterior_mean_passengers": mu,
                "posterior_sd": sd,
            })

        diag = json.loads(diag_file.read_text(encoding="utf-8")) if diag_file.exists() else {}
        run_manifest.append({
            "pattern_id": pid,
            "runs": diag.get("runs", ""),
            "stops": diag.get("stops", ""),
            "candidate_od_cells": diag.get("candidate_od_cells", ""),
            "total_passengers": diag.get("total_passengers", ""),
            "posterior_samples_saved": diag.get("posterior_samples_saved", ""),
            "mh_acceptance_rate": diag.get("mh_acceptance_rate_given_feasible", diag.get("mh_acceptance_rate", "")),
            "elapsed_seconds": diag.get("elapsed_seconds", ""),
        })

        for r in read_csv(run_file):
            hour_str = r.get("departure_hour_decimal", "")
            try:
                hour = float(hour_str)
            except Exception:
                period = "unassigned"
            else:
                period = assign_time_period(hour, time_periods)

            key = (period, r["global_od_id"])
            mu = float(r["posterior_mean_passengers"])
            sd = float(r["posterior_sd"])

            time_agg[key]["posterior_mean_passengers"] += mu
            time_agg[key]["posterior_variance_sum"] += sd ** 2
            time_agg[key]["origin_stop"] = r["origin_stop"]
            time_agg[key]["destination_stop"] = r["destination_stop"]
            time_agg[key]["run_count_cells"] += 1

            global_run_rows.append({
                "run_id": r["run_id"],
                "pattern_id": pid,
                "service_date": r.get("service_date", ""),
                "departure_datetime": r.get("departure_datetime", ""),
                "time_period_aggregated": period,
                "global_od_id": r["global_od_id"],
                "origin_stop": r["origin_stop"],
                "destination_stop": r["destination_stop"],
                "posterior_mean_passengers": r["posterior_mean_passengers"],
                "posterior_sd": r["posterior_sd"],
            })

    global_rows = []
    for od_id, v in sorted(global_od.items()):
        sd = math.sqrt(v["posterior_variance_sum"])
        global_rows.append({
            "global_od_id": od_id,
            "origin_stop": v["origin_stop"],
            "destination_stop": v["destination_stop"],
            "posterior_mean_passengers": round(v["posterior_mean_passengers"], 6),
            "posterior_sd_independence_approx": round(sd, 6),
            "patterns_contributing": "|".join(sorted(v["patterns_contributing"])),
            "n_patterns_contributing": len(v["patterns_contributing"]),
        })

    by_time_rows = []
    for (period, od_id), v in sorted(time_agg.items()):
        by_time_rows.append({
            "time_period": period,
            "global_od_id": od_id,
            "origin_stop": v["origin_stop"],
            "destination_stop": v["destination_stop"],
            "posterior_mean_passengers": round(v["posterior_mean_passengers"], 6),
            "posterior_sd_independence_approx": round(math.sqrt(v["posterior_variance_sum"]), 6),
            "run_od_cells_contributing": v["run_count_cells"],
        })

    write_csv(
        output_dir / "global_od_summary.csv",
        [
            "global_od_id", "origin_stop", "destination_stop",
            "posterior_mean_passengers", "posterior_sd_independence_approx",
            "patterns_contributing", "n_patterns_contributing",
        ],
        global_rows,
    )

    write_csv(
        output_dir / "global_od_by_time_period.csv",
        [
            "time_period", "global_od_id", "origin_stop", "destination_stop",
            "posterior_mean_passengers", "posterior_sd_independence_approx",
            "run_od_cells_contributing",
        ],
        by_time_rows,
    )

    write_csv(
        output_dir / "global_od_by_pattern.csv",
        [
            "pattern_id", "global_od_id", "origin_stop", "destination_stop",
            "posterior_mean_passengers", "posterior_sd",
        ],
        by_pattern,
    )

    write_csv(
        output_dir / "global_run_od_mean.csv",
        [
            "run_id", "pattern_id", "service_date", "departure_datetime",
            "time_period_aggregated", "global_od_id", "origin_stop", "destination_stop",
            "posterior_mean_passengers", "posterior_sd",
        ],
        global_run_rows,
    )

    write_csv(
        output_dir / "run_manifest.csv",
        [
            "pattern_id", "runs", "stops", "candidate_od_cells", "total_passengers",
            "posterior_samples_saved", "mh_acceptance_rate", "elapsed_seconds",
        ],
        run_manifest,
    )


def zip_output(output_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(output_dir.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(output_dir.parent))


# -----------------------------
# CLI
# -----------------------------

def select_patterns(package_dir: Path, pattern_arg: str, min_runs: int, include_not_recommended: bool) -> List[str]:
    manifest = read_csv(package_dir / "pattern_model_manifest.csv")

    if pattern_arg.lower() == "recommended":
        patterns = []
        for r in manifest:
            if r["included_in_input_package"] != "Yes":
                continue
            runs = int(r["eligible_runs_strict"])
            if runs >= min_runs:
                patterns.append(r["pattern_id"])
        return patterns

    if pattern_arg.lower() == "all":
        patterns = []
        for r in manifest:
            if r["included_in_input_package"] == "Yes":
                if include_not_recommended or int(r["eligible_runs_strict"]) >= min_runs:
                    patterns.append(r["pattern_id"])
        return patterns

    patterns = [p.strip() for p in pattern_arg.split(",") if p.strip()]
    return patterns


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Static Bayesian OD estimator for Line 510 per-pattern input package."
    )
    parser.add_argument(
        "--input-package",
        type=Path,
        default=DEFAULT_INPUT_PACKAGE,
        help="Prepared input package directory or ZIP.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for OD estimation outputs.",
    )
    parser.add_argument(
        "--patterns",
        default="recommended",
        help="Pattern selection: 'recommended', 'all', or comma-separated IDs like P001,P002.",
    )
    parser.add_argument("--min-runs", type=int, default=20, help="Minimum strict runs for recommended/all selection.")
    parser.add_argument("--include-not-recommended", action="store_true", help="Include patterns below min-runs when --patterns all.")
    parser.add_argument("--iterations", type=int, default=5000, help="Total MCMC iterations per pattern. Default: 5000.")
    parser.add_argument("--burn-in", type=int, default=2500, help="Burn-in iterations per pattern. Default: 2500.")
    parser.add_argument("--thin", type=int, default=10, help="Keep one posterior sample every N iterations after burn-in. Default: 10.")
    parser.add_argument("--alpha", type=float, default=1.0, help="Dirichlet prior concentration for destination probabilities.")
    parser.add_argument("--mh-steps-per-run", type=int, default=100, help="Symmetric unit-cycle MH attempts per run per iteration. Default: 100; fast with Numba.")
    parser.add_argument("--seed", type=int, default=20260523, help="Random seed.")
    parser.add_argument(
        "--time-periods",
        default="morning=5-9,midday=9-15,afternoon=15-19,evening=19-24,night=0-5",
        help="Aggregation periods, e.g. morning=5-9,midday=9-15,afternoon=15-19,evening=19-24,night=0-5",
    )
    parser.add_argument("--no-save-samples", action="store_true", help="Do not save posterior sample arrays.")
    parser.add_argument("--quiet", action="store_true", help="Reduce progress logging.")
    parser.add_argument("--zip-results", action="store_true", help="Create a ZIP archive of output-dir after completion.")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only load selected pattern inputs and check feasible initial OD matrices; do not run MCMC.",
    )

    args = parser.parse_args()

    if args.burn_in >= args.iterations and not args.validate_only:
        parser.error("--burn-in must be smaller than --iterations")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    package_dir = maybe_extract_package(args.input_package, args.output_dir / "_work")

    patterns = select_patterns(package_dir, args.patterns, args.min_runs, args.include_not_recommended)
    if not patterns:
        raise RuntimeError("No patterns selected.")

    time_periods = parse_time_periods(args.time_periods)

    print("Input package:", package_dir)
    print("Output directory:", args.output_dir.resolve())
    print("Selected patterns:", ", ".join(patterns))
    print("Method: corrected accelerated static Bayesian per-pattern OD; no temporal GP.")
    print("Time is retained only for post-estimation aggregation.")
    print()

    estimator_manifest = {
        "input_package": str(args.input_package),
        "resolved_package_dir": str(package_dir),
        "output_dir": str(args.output_dir),
        "patterns": patterns,
        "method": "corrected accelerated static Bayesian per-pattern OD; no temporal GP",
        "iterations": args.iterations,
        "burn_in": args.burn_in,
        "thin": args.thin,
        "alpha": args.alpha,
        "mh_steps_per_run": args.mh_steps_per_run,
        "seed": args.seed,
        "time_periods": args.time_periods,
        "validate_only": bool(args.validate_only),
    }

    if args.validate_only:
        validation_rows = []
        for pid in patterns:
            data = load_pattern_data(package_dir, pid)
            ok = True
            for t in range(data.boarding.shape[0]):
                X = greedy_feasible_od(data.boarding[t], data.alighting[t])
                check_margins(X, data.boarding[t], data.alighting[t])
            validation_rows.append({
                "pattern_id": pid,
                "runs": data.boarding.shape[0],
                "stops": data.boarding.shape[1],
                "candidate_od_cells": len(data.od_cells),
                "total_passengers": int(data.boarding.sum()),
                "feasible_initial_od": "Yes" if ok else "No",
            })
        write_csv(args.output_dir / "validate_only_summary.csv", list(validation_rows[0].keys()), validation_rows)
        estimator_manifest["validation_patterns"] = validation_rows
        (args.output_dir / "estimator_manifest.json").write_text(
            json.dumps(estimator_manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print("Validation complete:", args.output_dir / "validate_only_summary.csv")
        return 0

    all_diags = []
    for n, pid in enumerate(patterns, start=1):
        print(f"=== Pattern {n}/{len(patterns)}: {pid} ===", flush=True)
        data = load_pattern_data(package_dir, pid)
        result = estimate_pattern_static(
            data=data,
            iterations=args.iterations,
            burn_in=args.burn_in,
            thin=args.thin,
            alpha=args.alpha,
            mh_steps_per_run=args.mh_steps_per_run,
            seed=args.seed + n * 1009,
            output_dir=args.output_dir,
            save_samples=not args.no_save_samples,
            verbose=not args.quiet,
        )
        all_diags.append(result["diagnostics"])

    aggregate_global_outputs(args.output_dir, time_periods)

    estimator_manifest["pattern_diagnostics"] = all_diags
    (args.output_dir / "estimator_manifest.json").write_text(
        json.dumps(estimator_manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if args.zip_results:
        zip_path = args.output_dir.with_suffix(".zip")
        zip_output(args.output_dir, zip_path)
        print("Results ZIP:", zip_path)

    print("Done.")
    print("Key outputs:")
    print(" -", args.output_dir / "global_od_summary.csv")
    print(" -", args.output_dir / "global_od_by_time_period.csv")
    print(" -", args.output_dir / "global_od_by_pattern.csv")
    print(" -", args.output_dir / "pattern_results/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
