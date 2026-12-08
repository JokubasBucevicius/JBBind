# training

Code that trains and evaluates the models.

- `train_multilabel.py`: data loading and the shared training and evaluation functions.
- `cluster_weights.py`: sequence-cluster reweighting of the training chains.
- `program/`: the entry point and its modules.
  - `main.py`: train one architecture on one setup (`--setup dna_rna --arch gnn`).
  - `setups.py`: the five label setups, built from the four base binding columns (homo, hetero, DNA, RNA).
  - `architectures.py`: the four architectures.
  - `datamodule.py`, `trainer.py`, `benchmarks.py`, `config.py`: data, training loop, metrics, settings.
  - `final_test.py`, `three_class_test.py`, `testset.py`, `label_stats.py`: scoring on the held-out test sets and label statistics.
  - `aggregate.py`, `final_report.py`, `results_to_txt.py`: collect the per-run outputs into the tables in `../results`.
