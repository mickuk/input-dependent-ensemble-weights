# Reproduction guide

Run everything from the repository root.

## Setup

```bash
uv sync --extra dev
```

## Full run

```bash
bash run_all.sh
```

Writes all results to `outputs/final/`.

## Individual steps

### Simulation G1 (plan 4.2)

```bash
uv run python experiments/exp_g1.py --output-dir outputs/final/g1          # full plan grid
uv run python experiments/exp_g1.py --reps 20 --output-dir outputs/quick/g1  # quick check
uv run python report_build/make_figures.py --input-dir outputs/final       # figure of the gate
```

The full grid has 5600 repetitions (500 for h = 0, 100 otherwise) and takes about 35 minutes on 16 cores (about 9 CPU-hours). Results: `results.csv` (one row per repetition) and `summary.csv` (means per setting).

### Real datasets (plan 4.3-4.4)

```bash
uv run python experiments/exp_real.py --output-dir outputs/final/real                  # 24 tasks x 10 splits
uv run python experiments/exp_real.py --splits 2 --output-dir outputs/quick/real       # quick check
uv run python experiments/exp_real.py --tasks 31 3 --splits 1 --output-dir outputs/try  # chosen tasks
```

The first run downloads the datasets to `openml_cache/` and stores the base-model predictions in `outputs/preds/` (one `.npz` file per task and outer split); later runs reuse them. Every finished (task, split) is saved in `<output-dir>/rows/`, so an interrupted run continues where it stopped. Results: `results.csv` (one row per task and split) and `summary.csv` (means per dataset, gains in points).

### Analysis and figures

```bash
uv run python experiments/analysis.py --input-dir outputs/final       # RQ1 tests, gate check
uv run python report_build/make_figures.py --input-dir outputs/final  # all report figures
uv run python examples/visual_demo.py                                 # demo figures
```

TODO: `exp_g2.py`, `make_tables.py`.
