# results

Evaluation output, from `training/program`.

- `c40/`, `c70/`, `c95/`: scores on each non-redundant test subset.
  - `all_metrics.csv`, `all_labels_metrics.csv`, `summary.txt`: all 20 runs (5 setups x 4 architectures), per setup and per label.
  - `label_distribution*.csv`, `train_vs_test.csv`: label counts for the test subset and comparison with training.
  - `<setup>/`: `comparison.csv` for the setup and `<arch>/metrics.json` for each architecture.
  - `three_class/`: results for the three-class variant on `dna_rna` and `homo_hetero`.
- `internal_split/`: scores on the internal 20 % test split of the training set (`results.txt`, `all_runs_metrics.csv`, `three_class/`).

Main metrics are PR-AUC, ROC-AUC and F1 at threshold 0.5.
