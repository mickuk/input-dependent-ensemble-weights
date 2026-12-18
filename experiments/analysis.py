"""Statistical analysis of RQ1-RQ3 (plan 4.6). Reads CSV files only.

RQ1: Wilcoxon on normalized G_rew, bootstrap CI of the median,
     per-dataset Nadeau-Bengio t-tests with Holm.
RQ2: share of G_rew on top-20% spread; z vs x comparisons; P3 in G2.
RQ3: Friedman + critical difference diagram, planned pairwise Wilcoxon,
     "do no harm" for the gate, 2x2 table, Clopper-Pearson rates in G1.
"""


def nadeau_bengio_t_test(differences, n_train, n_test):
    """Corrected resampled t-test over the outer splits."""
    raise NotImplementedError


def holm(p_values):
    """Holm-adjusted p-values."""
    raise NotImplementedError


def main():
    raise NotImplementedError


if __name__ == "__main__":
    main()
