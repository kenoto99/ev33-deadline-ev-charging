# EV33 reproducibility package

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24852065.svg)](https://doi.org/10.5281/zenodo.24852065)

Archived release v1.0.0: doi:10.5281/zenodo.24852065

Regenerates every result in "Voltage and Thermal Limits on Deadline-Constrained Electric Vehicle Charging: A Reproducible 33-Bus Study" (Experiments A to E, Tables II to VII, Figs. 2 to 5).

## Citation
See `CITATION.cff`. Code: MIT License (`LICENSE`); result files: CC BY 4.0 (`LICENSE-DATA`).

## Requirements
Python 3.9 or later, NumPy, SciPy (1.9 or later, for the HiGHS LP solver).

## Run
    python ev33_repro.py --out results --days 30   # about 10 min on Linux x86-64
    python summarize.py results               # writes results/summary.json

## Files
- `ev33_repro.py`: feeder data (from the original Julia script), backward/forward sweep, nodal-admittance replay, Experiments A to E.
- `summarize.py`: aggregates the raw outputs into the values printed in the paper.
- `results/A_EV33.json`, `results/A_case33bw.json`: interval-level results of the aggregate-load experiment (288 intervals x 4 policies).
- `results/A_*_replay.json`: nodal replay of the 576 zero-EV and uncontrolled snapshots.
- `results/fleet_results_ABCDE.json`: one record per experiment, feeder variant, source mode, early-departure shift and day (one record per day and configuration; 30 days), with served energy, fully served sessions, eligible-interval checks and replay statistics per policy.
- `results/summary.json`: the numbers used in the manuscript.

## Conventions
- Interval t = 0..287 (5 min). Native load uses Eq. (6) with seed s; sessions use numpy default_rng((s, 1)); the 64 early-departing sessions use default_rng((s, 2)); days s = 100..129 (`--days 30`); `--days 5` reproduces the earlier five-day run (seeds 100..104).
- Session energies are battery-side; grid-side = battery-side / 0.92.
- "case33bw" variant: bus 30 reactive load 600 kvar and branch 11-12 reactance 0.1238 ohm (MATPOWER 6.0 case33bw); "EV33": values of the original Julia script (60 kvar, 1.1238 ohm).
- Ratings (Experiments C to E): 250 A per branch (current base 456.0 A) and 4.5 MVA at the source. These ratings, the tap logic and all demand data are synthetic or assumed.

## Verification
The script (SHA-256 prefix 29b9cfac3637) was run with `--days 30` on Linux x86-64 (577 s) and on an Apple M1 Pro (1,015 s; all 510 day-level records identical to 6 decimal places); all tabulated values agreed. The files in `results/` are from the Linux run. `summary.json` reports 30-day means and, in `*_ci` fields, [mean, half-width of the 95% t interval]; differences are paired by day.
