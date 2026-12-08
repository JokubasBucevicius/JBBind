# dataset_preparation

Scripts that build the dataset from raw PPI3D, run in numeric order.

1. `1_filter_ppi3d.py`: drop antibodies, cross-taxonomy pairs, ribosomes and nucleosomes.
2. `2_build_unified_graphs.py`: classify each complex (homo / hetero / DNA / RNA), download the PDB, build per-chain graphs and per-residue binding labels.
3. `3_generate_fasta.py`: write the chain sequences as FASTA.
4. `4_esm2_extract.py`: extract ESM-2 embeddings for each chain.
5. `5_make_test_sets.py`: cut the c40 / c70 / c95 non-redundant test subsets.

Also here: `eda_ppi3d.py` (dataset statistics, output `eda_ppi3d.png`) and `tools/` (the structure-description executable used by step 2).

Paths in the scripts are hard-coded to the original cluster layout.
