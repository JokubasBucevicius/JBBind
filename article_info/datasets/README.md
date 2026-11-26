# datasets

Dataset definitions and examples. Full graphs, structures and embeddings are too large to keep here.

- `DATASETS.tsv`: one row per set (training set, test set, c40, c70, c95) with entry and chain counts and the definition.
- `c40/`, `c70/`, `c95/`: the test CSV for each non-redundant subset (test chains whose 40 / 70 / 95 % sequence cluster is absent from the training set).
- `example_complex/`: the filtered training CSV and FASTA, plus one example chain (`11bg_A`) showing the graph, structure and embedding formats.
