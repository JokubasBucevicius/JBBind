"""Score ScanNet and MPBind against the same labels as the trained models.

Three prediction sources, three different residue conventions, so each needs its
own join and each join is verified rather than assumed:

* **our models** -- ``predictions.npz`` is one flat array concatenated over
  chains, with no chain or residue column. The order is reconstructable
  (sorted chains, testset._align's keep mask, chains whose setup labels are all
  zero skipped) and the reconstruction is *checked* by comparing the rebuilt
  labels against the stored ``y_true`` element by element.
* **ScanNet** -- writes real PDB numbering, so ``Residue Index`` joins straight
  onto ``ID_resSeq``.
* **MPBind** -- renumbers residues 1..N and collapses gaps, so its rows are
  joined positionally against the graph's residue order, with the residue-name
  sequence as the checksum.

All three are then restricted to the surface residues (``sas_area > 0``) that
the models were scored on.

    python baselines/score_baselines.py --out baselines/baseline_comparison.csv
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from tqdm import tqdm

REPO = "/home/jokubasb/protein_protein"
sys.path.insert(0, os.path.join(REPO, "all_class/training/program"))

import testset                      # noqa: E402
from setups import SETUPS           # noqa: E402

GRAPHS = os.path.join(REPO, "all_class/test_graphs/test_graphs")
CACHE = os.path.join(REPO, "all_class/training/test_cache")
EMB = os.path.join(REPO, "emb")
SCANNET = os.path.join(REPO, "all_class/scannet_work/predictions")
SCANNET_MSA = os.path.join(REPO, "all_class/scannet_work_msa/predictions")

#: ScanNet's two published models, scored as separate rows so the cost of
#: running without alignments is measured rather than asserted.
SCANNET_MODELS = (("ScanNet", SCANNET), ("ScanNet-MSA", SCANNET_MSA))
GRAPHBIND = os.path.join(REPO, "all_class/graphbind_work")
EQUIPNAS = os.path.join(REPO, "all_class/equipnas_work/predictions")

# Set from --level in main(). The cluster level changes which chains are scored and
# which of our runs to read, but never the baselines' per-chain predictions -- those
# are keyed by chain, so a wider slice reuses the narrower one's outputs and only adds
# the chains it did not already cover.
RESULTS = os.path.join(REPO, "all_class/training/test_results_nr40")
MPBIND_ROOTS = [os.path.join(REPO, "all_class/mpbind_work")]

# MPBind ran in three passes -- the c40 set, the c95 delta, and the 336 chains that
# pass left unfinished -- so a level reads every work root covering its chains.
MPBIND_ALL = ["all_class/mpbind_work",
              "all_class/mpbind_work_c95new",
              "all_class/mpbind_work_c95tail"]

LEVELS = {
    "40": {"results": "all_class/training/test_results_nr40",
           "map": "baselines/mpbind_chain_map.csv",
           "mpbind": ["all_class/mpbind_work"]},
    "70": {"results": "all_class/training/test_results_nr70",
           "map": "baselines/mpbind_chain_map_c70.csv",
           "mpbind": MPBIND_ALL},
    "95": {"results": "all_class/training/test_results_nr95",
           "map": "baselines/mpbind_chain_map_c95.csv",
           "mpbind": MPBIND_ALL},
}


# ------------------------------------------------------------------ graph side
_graph_cache: Dict[str, pd.DataFrame] = {}


def graph_residues(chain: str) -> pd.DataFrame:
    """Per-residue table in graph (file) order: ID_resSeq, ID_resName, surface."""
    if chain not in _graph_cache:
        raw = pd.read_csv(os.path.join(GRAPHS, chain, "graph_nodes.csv"),
                          usecols=["ID_resSeq", "ID_iCode", "ID_resName", "sas_area"])
        agg = (raw.groupby(["ID_resSeq", "ID_iCode", "ID_resName"], sort=False)["sas_area"]
                  .sum().reset_index())
        agg["surface"] = agg["sas_area"] > 0
        _graph_cache[chain] = agg
    return _graph_cache[chain]


def emb_size(chain: str) -> Optional[int]:
    """Length of the ESM embedding, via testset._esm so the unwrapping of the
    saved dict ({'representations': {layer: tensor}}) matches exactly what the
    scoring run did."""
    e = testset._esm(chain, EMB)
    return None if e is None else e.shape[0]


# ------------------------------------------------- our models: rebuild the index
# Two residue conventions among the trained models, so two indices:
#   "esm" (mlp, gnn_mlp, joint) -- needs an ESM embedding, and testset._align
#          drops residues indexing past its end.
#   "gnn"                       -- structural graph only, so every cached
#          surface residue survives and more chains qualify.
# For the protein setup that is 2,246,510 rows / 8,426 chains vs 2,418,450 /
# 8,487. The esm rows are a strict subset of the gnn rows, so everything is
# finally reported on the esm set and the gnn predictions are subset onto it --
# otherwise the architectures would be compared on different populations.
ARCH_INDEX = {"mlp": "esm", "gnn_mlp": "esm", "joint": "esm", "gnn": "gnn"}


def build_index(setup_name: str, names: List[str], mode: str):
    """(DataFrame[chain,id_res], labels, per-chain esm keep masks)."""
    setup = SETUPS[setup_name]
    chains, ids, labels, keeps = [], [], [], {}
    for name in names:
        entry = testset.load_entry(CACHE, name)
        if entry is None:
            continue
        if mode == "esm":
            n = emb_size(name)
            if n is None:
                continue
            aligned = testset._align(entry, n)
            if aligned is None:
                continue
            _, keep = aligned
        else:
            keep = np.ones(len(entry["id_res"]), dtype=bool)
        y4 = torch.from_numpy(entry["y4"][keep].astype(np.float32))
        yk = setup.derive_labels(y4).numpy()
        if yk.sum() == 0:            # the qualifying filter in TestSet.load_*
            continue
        chains.append(np.full(int(keep.sum()), name, dtype=object))
        ids.append(entry["id_res"][keep])
        labels.append(yk)
        keeps[name] = keep
    if not chains:
        return None
    index = pd.DataFrame({"chain": np.concatenate(chains), "id_res": np.concatenate(ids)})
    return index, np.vstack(labels), keeps


def verify(setup_name: str, arch: str, rebuilt: np.ndarray) -> bool:
    """The reconstruction is only trustworthy if it reproduces the stored y_true."""
    f = os.path.join(RESULTS, setup_name, arch, "predictions.npz")
    if not os.path.exists(f):
        return False
    y = np.load(f)["y_true"]
    if y.shape != rebuilt.shape or not np.array_equal(y, rebuilt):
        print(f"  [{setup_name}/{arch}] RECONSTRUCTION MISMATCH "
              f"(stored {y.shape}, rebuilt {rebuilt.shape})")
        return False
    return True


def gnn_to_esm_mask(names: List[str], gnn_keeps: Dict[str, np.ndarray],
                    esm_keeps: Dict[str, np.ndarray]) -> np.ndarray:
    """Boolean mask over the gnn rows selecting exactly the esm rows."""
    parts = []
    for name in names:
        if name not in gnn_keeps:
            continue
        n = int(gnn_keeps[name].sum())
        if name in esm_keeps:
            parts.append(esm_keeps[name])
        else:
            parts.append(np.zeros(n, dtype=bool))
    return np.concatenate(parts)


# -------------------------------------------------------------- baseline lookups
def scannet_probs(root: str = None, desc: str = "ScanNet") -> Dict[str, Dict[int, float]]:
    """chain -> {ID_resSeq: probability}. ScanNet keeps real PDB numbering.

    `root` defaults to the noMSA predictions; SCANNET_MSA holds the MSA model's,
    written in the same layout by baselines/slurm_scannet_msa.sh.
    """
    out = {}
    for f in tqdm(glob.glob(os.path.join(root or SCANNET, "*", "predictions_*.csv")),
                  desc=desc):
        chain = os.path.basename(f)[len("predictions_"):-4]
        d = pd.read_csv(f)
        out[chain] = dict(zip(d["Residue Index"].astype(int),
                              d["Binding site probability"].astype(float)))
    return out


def mpbind_probs() -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """chain -> (id_res array, prob matrix[n,5]), joined positionally."""
    out, mismatched = {}, 0
    tensors = [t for root in MPBIND_ROOTS
               for t in glob.glob(os.path.join(root, "shard_*", "pred", "*.tensor"))]
    for t in tqdm(tensors, desc="MPBind"):
        base = os.path.basename(t)[:-len("_v2.tensor")]
        chain = base.rsplit("_", 2)[0]          # strip the trailing _<chain>_<model>
        res_csv = t.replace(".tensor", ".residues.csv")
        if not os.path.exists(res_csv):
            continue
        p = torch.load(t, map_location="cpu").numpy()
        r = pd.read_csv(res_csv)
        g = graph_residues(chain)
        # Positional join, with the residue-name sequence as the checksum.
        if len(r) != len(g) or r["resname"].tolist() != g["ID_resName"].tolist():
            mismatched += 1
            continue
        out[chain] = (g["ID_resSeq"].to_numpy(), p)
    if mismatched:
        print(f"  MPBind: {mismatched} chain(s) failed the resname checksum -- excluded")
    return out


def graphbind_probs() -> Dict[str, Dict[int, Tuple[float, float]]]:
    """chain -> {ID_resSeq: (P_DNA, P_RNA)}.

    GraphBind reports real PDB numbering in `Residue_ID`, the same convention as
    ScanNet, so the join is on residue number rather than positional. It only has
    nucleic-acid models (PDNA/PRNA), which is why it never appears on the protein
    tasks.
    """
    out: Dict[str, Dict[int, Tuple[float, float]]] = {}
    if not os.path.isdir(GRAPHBIND):
        return out
    for qdir in tqdm(sorted(os.listdir(GRAPHBIND)), desc="GraphBind"):
        d = os.path.join(GRAPHBIND, qdir)
        dna = os.path.join(d, "DNA-binding_result.csv")
        rna = os.path.join(d, "RNA-binding_result.csv")
        if not (os.path.isfile(dna) and os.path.isfile(rna)):
            continue
        a, b = pd.read_csv(dna), pd.read_csv(rna)
        if len(a) != len(b) or not (a["Residue_ID"].values == b["Residue_ID"].values).all():
            print(f"  GraphBind: {qdir} DNA/RNA residue lists disagree -- excluded")
            continue
        out[qdir] = {int(r): (float(x), float(y)) for r, x, y in
                     zip(a["Residue_ID"], a["Probability"], b["Probability"])}
    return out


def equipnas_probs() -> Dict[str, Dict[int, Tuple[float, float]]]:
    """chain -> {ID_resSeq: (P_DNA, P_RNA)}, same shape as graphbind_probs().

    equipnas_predict.py writes one CSV per chain with the original PDB numbering
    (Residue_ID, iCode) restored from the 1..L renumbering EquiPNAS needs, so the
    join is on residue number like GraphBind's. Same chains as GraphBind
    (equipnas_prepare.py lays them out from graphbind_work).
    """
    out: Dict[str, Dict[int, Tuple[float, float]]] = {}
    if not os.path.isdir(EQUIPNAS):
        return out
    for f in sorted(glob.glob(os.path.join(EQUIPNAS, "*.csv"))):
        d = pd.read_csv(f)
        out[os.path.basename(f)[:-4]] = {
            int(r): (float(x), float(y))
            for r, x, y in zip(d["Residue_ID"], d["P_DNA"], d["P_RNA"])}
    return out


#: Published methods with one output channel per nucleic acid (DNA, RNA). They are
#: scored identically: max over the channels on the binary label, each channel on
#: its own sub-class, and only on the nucleic-only setups.
TWO_CHANNEL = (("GraphBind", graphbind_probs), ("EquiPNAS", equipnas_probs))

#: GraphBind's output channel for each label; None means max(P_DNA, P_RNA).
GRAPHBIND_CHANNEL = {"Nucleic acid": None, "DNA": 0, "RNA": 1}
GRAPHBIND_SETUPS = ("nucleic", "dna_rna")


def graphbind_scores(gb, index: pd.DataFrame, sname: str,
                     label: str) -> Optional[np.ndarray]:
    """GraphBind's score per index row (NaN where it has none), or None when
    GraphBind does not enter this setup/label.

    For the binary nucleic label the score is max(P_DNA, P_RNA) -- the model has
    no single "nucleic" output, and a residue binds either. For DNA/RNA the
    channels map one to one.

    Only on the nucleic-only setups. GraphBind was run on the chains that have a
    nucleic interface, so in `protein_nucleic` it would cover ~4% of the rows --
    a population with 25x the positive rate of the one every other model in
    that block is scored on.
    """
    if not gb or sname not in GRAPHBIND_SETUPS or label not in GRAPHBIND_CHANNEL:
        return None
    col = GRAPHBIND_CHANNEL[label]
    out = np.full(len(index), np.nan)
    for k, (c, i) in enumerate(zip(index.chain, index.id_res)):
        v = gb.get(c, {}).get(int(i))
        if v is not None:
            out[k] = max(v) if col is None else v[col]
    return out


# ------------------------------------------------------------------------ scoring
def metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    if y.sum() == 0 or y.sum() == len(y):
        return {"AUC": np.nan, "AUCPR": np.nan, "positives": int(y.sum()),
                "residues": len(y), "baseline": np.nan}
    return {"AUC": roc_auc_score(y, p),
            "AUCPR": average_precision_score(y, p),
            "positives": int(y.sum()), "residues": len(y),
            "baseline": float(y.mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None,
                    help="output csv (default: baselines/baseline_comparison[_c<level>].csv). "
                         "Level-derived so a c70 run cannot silently overwrite the c40 table.")
    ap.add_argument("--setups", nargs="+", default=["protein", "nucleic", "protein_nucleic"])
    ap.add_argument("--level", default="40", choices=sorted(LEVELS),
                    help="cluster level of the test slice (default 40)")
    ap.add_argument("--only-chains", default=None,
                    help="csv with a 'chain' column; score ONLY these chains. Used to "
                         "isolate the band a stricter level removes -- e.g. the 4,958 "
                         "chains in c95 but not c40, i.e. those with 40-95%% identity "
                         "to a training chain.")
    args = ap.parse_args()

    global RESULTS, MPBIND_ROOTS
    cfg = LEVELS[args.level]
    suffix = "" if args.level == "40" else f"_c{args.level}"
    out_path = args.out or os.path.join(
        REPO, f"baselines/baseline_comparison{suffix}.csv")
    RESULTS = os.path.join(REPO, cfg["results"])
    MPBIND_ROOTS = [os.path.join(REPO, m) for m in cfg["mpbind"]]

    # The chain map is the authority on which chains the slice contains -- the
    # mpbind_input folders are split across runs and would under-count.
    names = sorted(pd.read_csv(os.path.join(REPO, cfg["map"]), dtype=str)["chain"])
    print(f"cluster-{args.level} chains: {len(names):,}")
    print(f"  our runs: {RESULTS}")

    # Restricting rows, not the model runs: predictions stay exactly as computed on the
    # full slice and only the scored population narrows, so the numbers remain
    # comparable to the unrestricted table row for row.
    only = None
    if args.only_chains:
        only = set(pd.read_csv(args.only_chains, dtype=str)["chain"])
        print(f"  restricted to {len(only):,} chains from {args.only_chains}")

    sn = {m: scannet_probs(root, m) for m, root in SCANNET_MODELS}
    mp = mpbind_probs()
    two = {name: fn() for name, fn in TWO_CHANNEL}
    print(f"ScanNet chains {len(sn['ScanNet']):,}   "
          f"ScanNet-MSA chains {len(sn['ScanNet-MSA']):,}   "
          f"MPBind chains {len(mp):,}   "
          + "   ".join(f"{k} chains {len(v):,}" for k, v in two.items()))

    rows = []
    for sname in args.setups:
        setup = SETUPS[sname]

        esm = build_index(sname, names, "esm")
        gnn = build_index(sname, names, "gnn")
        if esm is None:
            continue
        index, y_esm, esm_keeps = esm
        if not verify(sname, "mlp", y_esm):
            print(f"[{sname}] skipping: esm index unverified")
            continue
        print(f"[{sname}] esm index verified: {y_esm.shape[0]:,} rows")

        sub = None
        if gnn is not None and verify(sname, "gnn", gnn[1]):
            sub = gnn_to_esm_mask(names, gnn[2], esm_keeps)
            print(f"[{sname}] gnn index verified: {gnn[1].shape[0]:,} rows "
                  f"-> {int(sub.sum()):,} shared with esm")

        sel = (index["chain"].isin(only).to_numpy() if only is not None
               else np.ones(len(index), dtype=bool))
        if not sel.any():
            print(f"[{sname}] no rows left after the chain restriction, skipped")
            continue
        if only is not None:
            print(f"[{sname}] restriction keeps {int(sel.sum()):,}/{len(sel):,} rows "
                  f"({index.loc[sel, 'chain'].nunique():,} chains)")

        for j, label in enumerate(setup.label_names):
            y = (y_esm[:, j] > 0).astype(int)[sel]

            for arch in ("mlp", "gnn", "gnn_mlp", "joint"):
                f = os.path.join(RESULTS, sname, arch, "predictions.npz")
                if not os.path.exists(f):
                    continue
                pr = np.load(f)["y_prob"][:, j]
                if ARCH_INDEX[arch] == "gnn":
                    if sub is None or len(pr) != len(sub):
                        continue
                    pr = pr[sub]
                if len(pr) != len(sel):
                    print(f"  [{sname}/{arch}] length {len(pr):,} != {len(sel):,}, skipped")
                    continue
                pr = pr[sel]
                rows.append({"setup": sname, "label": label, "model": arch,
                             "source": "ours", "coverage": 1.0, **metrics(y, pr)})

            if label == "Protein":
                for model, probs in sn.items():
                    if not probs:
                        continue
                    p = np.array([probs.get(c, {}).get(int(i), np.nan)
                                  for c, i in zip(index.chain, index.id_res)])[sel]
                    ok = ~np.isnan(p)
                    rows.append({"setup": sname, "label": label, "model": model,
                                 "source": "baseline", "coverage": float(ok.mean()),
                                 **metrics(y[ok], p[ok])})

            col = {"Protein": 0, "Nucleic acid": 1}.get(label)
            if col is not None:
                p = np.full(len(index), np.nan)
                pos = 0
                for c, grp in index.groupby("chain", sort=False):
                    n = len(grp)
                    if c in mp:
                        ids, mat = mp[c]
                        lut = {int(r): k for k, r in enumerate(ids)}
                        p[pos:pos + n] = [mat[lut[int(i)], col] if int(i) in lut else np.nan
                                          for i in grp.id_res]
                    pos += n
                p = p[sel]
                ok = ~np.isnan(p)
                rows.append({"setup": sname, "label": label, "model": "MPBind",
                             "source": "baseline", "coverage": float(ok.mean()),
                             **metrics(y[ok], p[ok])})

            for model, probs in two.items():
                p = graphbind_scores(probs, index, sname, label)
                if p is None:
                    continue
                p = p[sel]
                ok = ~np.isnan(p)
                if ok.any():
                    rows.append({"setup": sname, "label": label,
                                 "model": model, "source": "baseline",
                                 "coverage": float(ok.mean()),
                                 **metrics(y[ok], p[ok])})

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    pd.set_option("display.width", 150)
    print()
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
