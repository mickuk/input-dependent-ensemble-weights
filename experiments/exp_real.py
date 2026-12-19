"""Real datasets: 24 OpenML tasks x 10 outer splits (plan 4.3-4.4).

For every (task, outer split):
  1. preprocess on the training part (data.prepare_split);
  2. fit the five base models once and store their predictions in outputs/preds/;
  3. run pipeline.run_split (steps 2-9) and save one CSV row in <output-dir>/rows/.
Rows that already exist are skipped, so an interrupted run can be resumed.

Run (all tasks, all 10 splits):
    uv run python experiments/exp_real.py --output-dir outputs/final/real
Quick check (first 2 splits of every task):
    uv run python experiments/exp_real.py --splits 2 --output-dir outputs/quick/real
"""
import argparse
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from idew import config
from idew.base_models import (
    load_predictions,
    make_base_models,
    oof_and_test_predictions,
    save_predictions,
)
from idew.data import load_task, outer_splits, prepare_split, subsample
from idew.pipeline import run_split

ALL_TASKS = config.REGRESSION_TASKS + config.CLASSIFICATION_TASKS


def load_split(task_id, split_id):
    """Name, task type and the preprocessed data of one outer split."""
    X, y, is_classification, name = load_task(task_id)
    X, y = subsample(X, y, is_classification, config.MAX_ROWS, config.DATA_SEED)
    for current, train, test in outer_splits(y, is_classification, config.OUTER_FOLDS,
                                             config.OUTER_SEEDS):
        if current == split_id:
            return name, is_classification, prepare_split(X, y, train, test, is_classification)
    raise ValueError(f"task {task_id} has no split {split_id}")


def base_predictions(task_id, split_id, X_train, y_train, X_test, y_test, is_classification):
    """Step 1, computed once: read the stored predictions or fit the five base models."""
    path = config.PREDICTIONS_DIR / f"task{task_id}_split{split_id}.npz"
    if path.exists():
        stored = load_predictions(path)
        same_data = (np.array_equal(stored["y_train"], y_train)
                     and np.array_equal(stored["y_test"], y_test))
        if same_data:
            return stored["F_oof"], stored["F_test"]
    models = make_base_models(is_classification, seed=split_id)
    F_oof, F_test = oof_and_test_predictions(models, X_train, y_train, X_test,
                                             is_classification, seed=split_id)
    save_predictions(path, F_oof, F_test, y_train, y_test)
    return F_oof, F_test


def run_one(task_id, split_id, rows_dir, local):
    """One (task, split). Writes rows_dir/task<t>_split<s>.csv, or .error.txt on failure."""
    out = rows_dir / f"task{task_id}_split{split_id}.csv"
    if out.exists():
        return "skipped"
    warnings.filterwarnings("ignore")  # convergence warnings of the MLP and logistic models
    start = time.perf_counter()
    try:
        name, is_classification, (X_train, y_train, X_test, y_test) = load_split(task_id,
                                                                                split_id)
        F_oof, F_test = base_predictions(task_id, split_id, X_train, y_train, X_test, y_test,
                                         is_classification)
        seconds_base = time.perf_counter() - start
        results, _ = run_split(X_train, y_train, X_test, y_test, is_classification,
                               seed=split_id, predictions=(F_oof, F_test), local=local)
    except Exception:  # noqa: BLE001  any failure is saved and the other jobs go on
        error_file = rows_dir / f"task{task_id}_split{split_id}.error.txt"
        error_file.write_text(traceback.format_exc(), encoding="utf-8")
        return "error"
    row = {
        "task_id": task_id,
        "dataset": name,
        "kind": "classification" if is_classification else "regression",
        "split": split_id,
        "n_train": len(y_train),
        "n_test": len(y_test),
        "n_features": X_train.shape[1],
        **results,
        "seconds_base_models": seconds_base,
        "seconds": time.perf_counter() - start,
    }
    pd.DataFrame([row]).to_csv(out, index=False)
    return "done"


def summarize(results):
    """Means over the outer splits for each dataset; gains in points (x100)."""
    gain_columns = ["G_rew", "G_ext"] + [c for c in results.columns if c.startswith("gain_")]
    summary = results.groupby(["kind", "dataset"]).agg(
        splits=("split", "size"),
        n_train=("n_train", "first"),
        gate_on=("gate_on", "sum"),
        **{column: (column, "mean") for column in gain_columns},
    )
    summary[gain_columns] *= 100
    return summary.drop(columns=["gain_stacking"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", type=int, nargs="*", default=list(ALL_TASKS))
    parser.add_argument("--splits", type=int, default=config.OUTER_FOLDS
                        * len(config.OUTER_SEEDS), help="first N outer splits of each task")
    parser.add_argument("--no-local", action="store_true", help="skip k-NN-QP (step 8)")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--output-dir", default="outputs/final/real")
    args = parser.parse_args()

    out = Path(args.output_dir)
    rows_dir = out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)

    print("downloading / checking datasets ...")
    for task_id in args.tasks:  # sequential, so parallel jobs only read the cache
        load_task(task_id)

    jobs = [(task_id, split_id) for split_id in range(args.splits) for task_id in args.tasks]
    print(f"{len(jobs)} jobs")
    statuses = Parallel(n_jobs=args.n_jobs, verbose=10)(
        delayed(run_one)(task_id, split_id, rows_dir, not args.no_local)
        for task_id, split_id in jobs)
    print({status: statuses.count(status) for status in set(statuses)})
    for error_file in sorted(rows_dir.glob("*.error.txt")):
        print(f"ERROR in {error_file.name}:\n{error_file.read_text(encoding='utf-8')[-600:]}")

    results = pd.concat([pd.read_csv(f) for f in sorted(rows_dir.glob("*.csv"))],
                        ignore_index=True).sort_values(["kind", "task_id", "split"])
    results.to_csv(out / "results.csv", index=False)
    summary = summarize(results)
    summary.to_csv(out / "summary.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 30,
                           "display.precision", 2):
        print(summary)
    print(f"saved {out / 'results.csv'} and {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
