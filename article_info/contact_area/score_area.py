"""How much of the true interface *area* each method recovers, not only how many
interface residues.

Interface residues differ widely in how much contact area they carry: a residue
at the core of an interface buries tens of square angstroms, one at the rim a few.
Residue-count metrics weigh them equally. This script weighs each true site by its
Voronoi contact area with the task's partner and asks what share of that area the
method calls binding.

Contact area per residue: the per-atom ``bsite_area`` (Voronoi face area with the
partner chain, max over every complex the chain occurs in) summed over the
residue's atoms that carry the task's flag (``binds_protein`` / ``binds_nucleic``).
Residues are pooled by ``ID_resSeq`` exactly as ``train_multilabel`` pools them, so
the join onto the scored rows is one-to-one; it is checked by requiring
area > 0 exactly where the label is positive.

Cut-off: each method flags its top-k residues, k = number of true sites in the
task (the R-precision point of Table 3), so no method is helped or hurt by its
calibration. At that point residue recall = precision = R-precision; area recall
is the share of the true contact area on the flagged residues.

Population: the rows every compared method scores (each covers >= 99.3%), so all
methods are read on identical residues.

    python score_area.py      # c40; writes area_*.csv (and per-residue area_residues_*.npz)
    python plot_contact_area.py   # draws the figure from the CSVs
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score_baselines as SB          # noqa: E402

#: Outputs land beside this script.
OUT = os.path.dirname(os.path.abspath(__file__))
LEVEL = "40"

#: task -> (setup, label, graph flag column, methods compared)
TASKS = {
    "protein": ("protein", "Protein", "binds_protein",
                ["mlp", "gnn", "gnn_mlp", "joint", "ScanNet", "ScanNet-MSA", "MPBind"]),
    "nucleic": ("nucleic", "Nucleic acid", "binds_nucleic",
                ["mlp", "gnn", "gnn_mlp", "joint", "MPBind", "GraphBind", "EquiPNAS"]),
}

#: Contact-area bins for the per-bin recall, in square angstroms.
BINS = [0, 5, 10, 20, 40, 80, np.inf]
BIN_LABEL = ["<5", "5–10", "10–20", "20–40", "40–80", "≥80"]

N_BOOT = 500
SEED = 0


def _chain_areas(args):
    chain, flag = args
    raw = pd.read_csv(os.path.join(SB.GRAPHS, chain, "graph_nodes.csv"),
                      usecols=["ID_resSeq", "bsite_area", flag])
    raw["a"] = raw["bsite_area"] * (raw[flag] > 0)
    return chain, raw.groupby("ID_resSeq")["a"].sum()


def residue_areas(index: pd.DataFrame, flag: str) -> np.ndarray:
    chains = index["chain"].unique()
    with ProcessPoolExecutor(16) as pool:
        lut = dict(pool.map(_chain_areas, [(c, flag) for c in chains], chunksize=32))
    out = np.empty(len(index))
    pos = 0
    for c, grp in index.groupby("chain", sort=False):
        s = lut[c]
        out[pos:pos + len(grp)] = s.reindex(grp["id_res"].to_numpy()).to_numpy()
        pos += len(grp)
    return out


def method_scores(sname, label, methods, index, gnn_sub, sn, mp, two):
    """{method: score per index row (NaN where the method has none)}."""
    out = {}
    for m in methods:
        if m in SB.ARCH_INDEX:
            pr = np.load(os.path.join(SB.RESULTS, sname, m, "predictions.npz"))["y_prob"][:, 0]
            if SB.ARCH_INDEX[m] == "gnn":
                pr = pr[gnn_sub]
            assert len(pr) == len(index), (m, len(pr), len(index))
            out[m] = pr.astype(float)
        elif m in sn:
            probs = sn[m]
            out[m] = np.array([probs.get(c, {}).get(int(i), np.nan)
                               for c, i in zip(index.chain, index.id_res)])
        elif m == "MPBind":
            col = {"Protein": 0, "Nucleic acid": 1}[label]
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
            out[m] = p
        else:
            out[m] = SB.graphbind_scores(two[m], index, sname, label)
    return out


def flagged(p: np.ndarray, k: int) -> np.ndarray:
    f = np.zeros(len(p), dtype=bool)
    f[np.argsort(-p, kind="stable")[:k]] = True
    return f


def main() -> None:
    cfg = SB.LEVELS[LEVEL]
    SB.RESULTS = os.path.join(SB.REPO, cfg["results"])
    SB.MPBIND_ROOTS = [os.path.join(SB.REPO, m) for m in cfg["mpbind"]]
    names = sorted(pd.read_csv(os.path.join(SB.REPO, cfg["map"]), dtype=str)["chain"])

    sn = {m: SB.scannet_probs(root, m) for m, root in SB.SCANNET_MODELS}
    mp = SB.mpbind_probs()
    two = {name: fn() for name, fn in SB.TWO_CHANNEL}

    summary, per_bin, dist, paired = [], [], [], []
    rng = np.random.default_rng(SEED)
    for task, (sname, label, flag, methods) in TASKS.items():
        index, y_esm, esm_keeps = SB.build_index(sname, names, "esm")
        assert SB.verify(sname, "mlp", y_esm), f"{sname}: esm index unverified"
        gnn = SB.build_index(sname, names, "gnn")
        assert SB.verify(sname, "gnn", gnn[1]), f"{sname}: gnn index unverified"
        gnn_sub = SB.gnn_to_esm_mask(names, gnn[2], esm_keeps)
        y = (y_esm[:, 0] > 0)

        area = residue_areas(index, flag)
        bad = int(((area > 0) != y).sum())
        print(f"[{task}] {len(y):,} rows; label/area disagreements: {bad}")
        assert bad == 0, "contact area does not line up with the labels"

        scores = method_scores(sname, label, methods, index, gnn_sub, sn, mp, two)
        common = np.logical_and.reduce([~np.isnan(scores[m]) for m in methods])
        print(f"[{task}] rows scored by every method: {common.sum():,}/{len(common):,} "
              f"({index.chain[common].nunique():,} chains)")

        idx = index[common].reset_index(drop=True)
        y, area = y[common], area[common]
        scores = {m: s[common] for m, s in scores.items()}
        np.savez_compressed(os.path.join(OUT, f"area_residues_{task}.npz"),
                            chain=idx.chain.to_numpy(str), id_res=idx.id_res.to_numpy(),
                            y=y, area=area, **{m: scores[m] for m in methods})

        k = int(y.sum())
        bins = np.digitize(area, BINS[1:-1])            # 0..5 for positives
        a_tot = area.sum()
        for b, lab in enumerate(BIN_LABEL):
            sel = y & (bins == b)
            dist.append({"task": task, "bin": lab, "residues": int(sel.sum()),
                         "residue_share": sel.sum() / k,
                         "area_share": area[sel].sum() / a_tot})

        # chain-bootstrap: per-chain sums at the fixed full-data cut-off
        codes, uniq = pd.factorize(idx.chain)
        boot = rng.integers(0, len(uniq), size=(N_BOOT, len(uniq)))
        w = np.stack([np.bincount(r, minlength=len(uniq)) for r in boot])   # N_BOOT x chains

        def per_chain(v):
            return np.bincount(codes, weights=v, minlength=len(uniq))

        pos_c, area_c = per_chain(y.astype(float)), per_chain(area)
        boots = {}
        for m in methods:
            f = flagged(scores[m], k)
            hit_c = per_chain((f & y).astype(float))
            harea_c = per_chain(area * f)
            rec_b = (w @ hit_c) / (w @ pos_c)
            arec_b = (w @ harea_c) / (w @ area_c)
            gap_b = arec_b - rec_b
            boots[m] = (hit_c.sum() / k, harea_c.sum() / a_tot, rec_b, arec_b)
            summary.append({
                "task": task, "model": m, "residues": len(y), "sites": k,
                "chains": len(uniq),
                "residue_recall": hit_c.sum() / k,
                "residue_recall_lo": np.percentile(rec_b, 2.5),
                "residue_recall_hi": np.percentile(rec_b, 97.5),
                "area_recall": harea_c.sum() / a_tot,
                "area_recall_lo": np.percentile(arec_b, 2.5),
                "area_recall_hi": np.percentile(arec_b, 97.5),
                "gap": harea_c.sum() / a_tot - hit_c.sum() / k,
                "gap_lo": np.percentile(gap_b, 2.5), "gap_hi": np.percentile(gap_b, 97.5),
                # Probability-weighted versions: calibration-dependent, kept for reference.
                "mean_p_sites": float(scores[m][y].mean()),
                "area_weighted_p": float((scores[m] * area).sum() / a_tot),
            })
            for b, lab in enumerate(BIN_LABEL):
                sel = y & (bins == b)
                per_bin.append({"task": task, "model": m, "bin": lab,
                                "residues": int(sel.sum()),
                                "recall": float(f[sel].mean()) if sel.any() else np.nan,
                                "mean_p": float(scores[m][sel].mean()) if sel.any() else np.nan})

        # Paired differences, ours minus each published method, on the same replicates.
        for o in [m for m in methods if m in SB.ARCH_INDEX]:
            for b_ in [m for m in methods if m not in SB.ARCH_INDEX]:
                for j, metric in ((0, "residue_recall"), (1, "area_recall")):
                    d_b = boots[o][2 + j] - boots[b_][2 + j]
                    paired.append({"task": task, "ours": o, "published": b_,
                                   "metric": metric,
                                   "diff": boots[o][j] - boots[b_][j],
                                   "lo": np.percentile(d_b, 2.5),
                                   "hi": np.percentile(d_b, 97.5)})

    pd.set_option("display.width", 200)
    for name, rows in (("area_recall", summary), ("area_recall_bins", per_bin),
                       ("area_distribution", dist), ("area_paired", paired)):
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
        print(f"\n{name}.csv\n" + df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
