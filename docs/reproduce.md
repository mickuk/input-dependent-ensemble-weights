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

TODO: `exp_g2.py`, `exp_real.py`, `analysis.py`, `make_tables.py`.
