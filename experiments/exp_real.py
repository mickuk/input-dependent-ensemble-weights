"""Real datasets: 24 OpenML tasks x 10 outer splits (plan 4.3-4.4).

1. compute and save base predictions (outputs/preds/*.npz), once;
2. run pipeline.run_split on every split; outer splits may run in parallel here;
3. write one CSV row per (task, split, method).
"""


def main():
    raise NotImplementedError


if __name__ == "__main__":
    main()
