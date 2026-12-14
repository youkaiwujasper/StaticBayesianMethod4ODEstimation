# Static Bayesian Method for OD Estimation

Estimate how many passengers travel between each pair of ports on each sailing, given only boarding and alighting totals at each stop. Developed for ferry Line 510. The example uses synthetic counts only. Kolumbus operating records are excluded.

## Quick start

From the repository root, run these commands in a Python environment with NumPy and Numba support.

```sh
python -m pip install -r requirements.txt
python make_example.py
python static_bayesian_od_estimator.py --input-package example_input --output-dir example_results --iterations 200 --burn-in 100 --thin 5
```

The example generates 20 sailings serving A, B, C and D in order. Open `example_results/pattern_results/P001/run_od_mean.csv` to see estimated passenger counts for each sailing. For any sailing, sum the estimates starting at A to recover the observed boardings at A. Sum those ending at C to recover the alightings at C, allowing for CSV rounding.

This short run checks the installation. For research, use longer chains, compare independent seeds and assess convergence before interpreting estimates.

## Method

Group sailings by their complete ordered sequence of stops. For each origin, all sailings in a group share a probability vector over downstream destinations. Each sailing retains its own boarding and alighting constraints.

1. Sample integer OD tables using Metropolis–Hastings. A move changes four cells while preserving every boarding and alighting total.
2. Update each origin's destination probabilities from a Dirichlet posterior using the sampled counts pooled across sailings in the group.
3. Average retained samples to estimate passenger flows. Posterior means can be fractional.

This static adaptation draws on [Chen, Cheng and Sun, Bayesian Inference of Time-Varying Origin-Destination Matrices from Boarding/Alighting Counts for Transit Services](https://arxiv.org/abs/2403.04742). Departure times are used for aggregation only. The estimator does not fit a temporal Gaussian process.

## Using your own data

Use the generated directory as a template. Pass its path or a ZIP archive with the same structure to `--input-package`. Run with `--validate-only` first. The default selection requires at least 20 eligible sailings per included pattern. Use `--patterns P001` to select a specific group.

| File | Contents |
| --- | --- |
| `pattern_model_manifest.csv` | One row per stopping pattern with its ID, inclusion flag and run count |
| `pattern_inputs/P001/stations.csv` | Stops in sailing order |
| `pattern_inputs/P001/allowed_od_cells.csv` | All downstream pairs with consistent global OD IDs across patterns |
| `pattern_inputs/P001/run_metadata.csv` | One row per sailing with its ID, index and decimal departure hour |
| `pattern_inputs/P001/counts_long.csv` | One row per sailing and stop with nonnegative integer boardings and alightings |

Repeat the P001 directory layout for each group. Prepare counts before estimation. Total boardings must equal total alightings on every sailing, and passengers must board before they can alight. The estimator expects cleaned data and does not infer missing stop records from raw logs.

## Results

- `global_od_summary.csv` aggregates flows across sailings and patterns.
- `global_od_by_pattern.csv` and `global_od_by_time_period.csv` break down flows by stopping pattern and departure period.
- `pattern_results/<pattern_id>/` contains sailing-level estimates, pattern summaries and sampling diagnostics.

Run `python static_bayesian_od_estimator.py --help` for sampling and output options.
