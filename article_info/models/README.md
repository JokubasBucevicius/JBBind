# models

Trained checkpoints, one `model.pt` per run, laid out as `<setup>/<architecture>/model.pt`.

- Setups (the prediction task): `protein`, `nucleic`, `protein_nucleic`, `homo_hetero`, `dna_rna`.
- Architectures: `mlp`, `gnn`, `gnn_mlp`, `joint`.

20 checkpoints in total. Evaluation results are in `../results`.
