"""Figure 4 of the article: interface contact area against residue count, c40.

Reads the CSVs that score_area.py writes beside this script and draws, per task
(protein, nucleic acid), one row of three panels:

  a  how interface residues and their contact area spread over contact-area bins;
  b  the share of true sites each method flags in each bin;
  c  the share of interface residues (light) and of contact area (solid) each
     method flags, with 95% chain-bootstrap intervals.

Every method flags as many residues as there are true sites (the R-precision
cut-off), so calibration does not enter.

    python plot_contact_area.py      # writes ../visualizations/Figure_04_contact_area.png
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                  # noqa: E402
import matplotlib.ticker                         # noqa: E402
import numpy as np                               # noqa: E402
import pandas as pd                              # noqa: E402
from matplotlib.lines import Line2D              # noqa: E402
from matplotlib.patches import Patch             # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
#: The figure goes with the article's other figures (PNG only, as there).
OUT = os.path.join(HERE, "..", "visualizations", "Figure_04_contact_area.png")

plt.rcParams.update({
    "font.size": 7.2, "axes.titlesize": 8, "axes.labelsize": 7.4,
    "legend.fontsize": 6.8, "xtick.labelsize": 6.6, "ytick.labelsize": 6.6,
    "axes.linewidth": 0.6, "grid.linewidth": 0.4, "lines.linewidth": 1.15,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
})
GRID = dict(color="#d8d8d4", linestyle="-", linewidth=0.4, alpha=0.9)

#: The article's method palette: colour, line style, label, marker. Our models
#: solid, published methods dashed, one marker shape each, so identity never
#: rests on colour alone.
STYLE = {
    "gnn_mlp":     ("#009E73", "-",  "GNN+MLP", "^"),
    "joint":       ("#CC79A7", "-",  "Joint", "D"),
    "ScanNet":     ("#D55E00", "--", "ScanNet (noMSA)", "v"),
    "ScanNet-MSA": ("#AA3377", ":",  "ScanNet (MSA)", "<"),
    "MPBind":      ("#E69F00", "--", "MPBind v2", "P"),
    "GraphBind":   ("#333333", "-.", "GraphBind", "X"),
    "EquiPNAS":    ("#4B0082", (0, (3, 1, 1, 1, 1, 1)), "EquiPNAS", "*"),
}
#: Size factors so the marker shapes look equally heavy.
MS_SCALE = {"^": 1.3, "D": 0.85, "v": 1.3, "<": 1.3, "P": 1.35, "X": 1.25, "*": 1.0}

#: Methods per task: the article's Table 4 rows.
MODELS = {
    "protein": ["gnn_mlp", "joint", "ScanNet", "ScanNet-MSA", "MPBind"],
    "nucleic": ["gnn_mlp", "joint", "MPBind", "GraphBind", "EquiPNAS"],
}
TASKS = [("protein", "Protein"), ("nucleic", "Nucleic acid")]


def series(m, ms=3.0, **extra):
    colour, ls, _, mk = STYLE[m]
    kw = dict(color=colour, linestyle=ls, marker=mk, ms=ms * MS_SCALE.get(mk, 1.0),
              markeredgewidth=0.3, markeredgecolor="white")
    kw.update(extra)
    return kw


def main() -> None:
    summ = pd.read_csv(os.path.join(HERE, "area_recall.csv"))
    bins = pd.read_csv(os.path.join(HERE, "area_recall_bins.csv"))
    dist = pd.read_csv(os.path.join(HERE, "area_distribution.csv"))

    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.75),
                             gridspec_kw=dict(width_ratios=[1.22, 1.22, 0.92]))
    used = []
    for row, (task, name) in enumerate(TASKS):
        ax_d, ax_b, ax_s = axes[row]
        d = dist[dist["task"] == task]
        labels = d["bin"].tolist()
        xs = np.arange(len(labels))

        # (a) residue count against contact area, per bin
        w = 0.38
        ax_d.bar(xs - w / 2 - 0.01, 100 * d["residue_share"], w, color="#b9b9b4",
                 label="interface residues")
        ax_d.bar(xs + w / 2 + 0.01, 100 * d["area_share"], w, color="#4d4d48",
                 label="contact area")
        ax_d.set_xticks(xs)
        ax_d.set_xticklabels(labels, fontsize=5.4)
        ax_d.set_xlim(-0.48, len(xs) - 0.52)
        ax_d.set_ylim(0, 100 * max(d["residue_share"].max(), d["area_share"].max()) * 1.4)
        ax_d.set_ylabel(f"{name}\nshare of interface (%)")
        ax_d.grid(True, axis="y", **GRID)
        ax_d.set_axisbelow(True)
        ax_d.legend(frameon=False, loc="upper left", handlelength=1.0)

        # (b) recall per contact-area bin
        b = bins[bins["task"] == task]
        for m in MODELS[task]:
            r = b[b["model"] == m].set_index("bin").reindex(labels)
            ax_b.plot(xs, r["recall"], **series(m, ms=3.4, lw=1.0))
            if m not in used:
                used.append(m)
        ax_b.set_xticks(xs)
        ax_b.set_xticklabels(labels, fontsize=5.4)
        ax_b.set_xlim(-0.48, len(xs) - 0.52)
        ax_b.set_ylabel("sites flagged")
        ax_b.set_ylim(0, 0.92)
        ax_b.grid(True, axis="y", **GRID)
        ax_b.set_axisbelow(True)

        # (c) share of residues (light) and of contact area (solid) flagged
        s = summ[summ["task"] == task].set_index("model")
        models = MODELS[task]
        ys = np.arange(len(models))[::-1]
        h = 0.38
        err = dict(elinewidth=0.5, ecolor="#5a5a55", capsize=0)
        for y0, m in zip(ys, models):
            r, col = s.loc[m], STYLE[m][0]
            for dy, key, alpha in ((h / 2 + 0.01, "residue_recall", 0.32),
                                   (-h / 2 - 0.01, "area_recall", 1.0)):
                v = r[key]
                ax_s.barh(y0 + dy, v, h, color=col, alpha=alpha,
                          xerr=[[v - r[f"{key}_lo"]], [r[f"{key}_hi"] - v]],
                          error_kw=err)
                ax_s.text(r[f"{key}_hi"] + 0.012, y0 + dy, f"{v:.2f}", va="center",
                          ha="left", fontsize=5.6,
                          fontweight="bold" if key == "area_recall" else "normal")
        ax_s.set_yticks(ys)
        ax_s.set_yticklabels([STYLE[m][2] for m in models], fontsize=6.0)
        ax_s.tick_params(axis="y", length=0)
        ax_s.set_ylim(-0.6, len(models) - 0.4)
        ax_s.set_xlim(0, 0.84)
        ax_s.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.2))
        ax_s.grid(True, axis="x", **GRID)
        ax_s.set_axisbelow(True)

        if row == 0:
            ax_d.set_title("a  Residues and contact area", loc="left", pad=4)
            ax_b.set_title("b  Sites flagged, by contact area", loc="left", pad=4)
            ax_s.set_title("c  Share of the interface flagged", loc="left", pad=4)
        ax_d.set_xlabel("contact area per residue (Å²)")
        ax_b.set_xlabel("contact area per residue (Å²)")
        ax_s.set_xlabel("share flagged")

    # The legend fills column by column; a blank entry keeps the two panel-c keys
    # together in the last column.
    handles = [Line2D([], [], label=STYLE[m][2], **series(m, ms=3.6)) for m in used]
    handles += [Patch(color="none", label=" ")] * ((-len(handles)) % 2)
    handles += [Patch(color="#4d4d48", alpha=0.32, label="c: interface residues (light)"),
                Patch(color="#4d4d48", label="c: contact area (solid)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.07))
    fig.subplots_adjust(wspace=0.42, hspace=0.42)
    fig.savefig(OUT, dpi=300)
    print(f"wrote {os.path.normpath(OUT)}")


if __name__ == "__main__":
    main()
