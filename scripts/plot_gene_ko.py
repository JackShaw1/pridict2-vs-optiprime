#!/usr/bin/env python
"""Figure 2b: per-gene in-silico knockout effects.

Twenty genes, ten mechanistic and ten random -- the first half of each ordered list in
abundance_panel.py, which figure 2a draws from too -- with the x axis ordered so the halves do not
interleave. The half is marked on the tick labels as well as by colour. Error bars carry the
spread across the spacer folds and seeds.

Style follows make_figures.py and plot_abundance_effect.py: Arial at 8 pt embedded as Type 42, no
gridlines, no on-figure title, fixed canvas at FIG_H inches.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = RES / "figures"

FIG_H = 2.7          # one panel, so shorter than figure 1
FIG_W = 5.1          # 20 rotated gene labels set the width; drawn at printed size
NAVY = "#2b5783"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
# SURFACE is pure white: these go to Illustrator and into a journal, where an off-white
# canvas prints as a visible grey panel against the page. The open markers in figure 1
# are filled with SURFACE too, so they stay true holes rather than near-white discs.
GRID, BASE, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"

FONT, PT = "Arial", 8
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [FONT], "font.size": PT,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    # SVG: "none" leaves every label as a <text> element naming Arial, so Illustrator opens it
    # as live, editable, re-settable type. The default, "path", converts text to outlines --
    # vector, but no longer text: you cannot fix a typo or restyle a label, and a screen reader
    # or a text search finds nothing. The trade is that the viewer must have Arial installed.
    "svg.fonttype": "none",
    "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT,
    "mathtext.bf": FONT, "mathtext.default": "regular",
    "axes.titlesize": PT, "axes.labelsize": PT,
    "xtick.labelsize": PT, "ytick.labelsize": PT,
    "legend.fontsize": PT, "figure.titlesize": PT,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.edgecolor": BASE, "axes.labelcolor": INK2, "axes.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "text.color": INK, "savefig.facecolor": SURFACE, "legend.frameon": False,
})


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(BASE)
    ax.spines["bottom"].set_color(BASE)
    ax.set_axisbelow(True)


def main() -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    src, stem, note = ("gene_ko_simulation.csv", "fig2b_gene_knockout",
                       "Grouped by spacers")
    d = pd.read_csv(RES / src)
    # mechanistic genes first, each half ordered by its own effect, so the comparison the figure
    # exists to make is a comparison of two blocks rather than of interleaved bars
    d = d.assign(_h=(d.half == "random").astype(int)).sort_values(
        ["_h", "ko_pp"], ascending=[True, False]).reset_index(drop=True)
    x = np.arange(len(d))
    is_mech = (d.half == "mechanistic").to_numpy()
    colour = np.where(is_mech, NAVY, MUTED)
    split = int(is_mech.sum()) - 0.5

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    # left margin fits the rotated two-line y label: on a fixed canvas nothing expands for it
    fig.subplots_adjust(left=0.135, right=0.995, top=0.955, bottom=0.265)

    ax.bar(x, d.ko_pp, width=0.62, color=colour, linewidth=0, zorder=2)
    ax.errorbar(x, d.ko_pp, yerr=d.ko_sd, fmt="none", ecolor=INK2, elinewidth=0.7,
                capsize=1.5, zorder=3)
    # the zero line is the entire claim of this chart -- which side a gene falls on
    ax.axhline(0, color=BASE, linewidth=1.0, zorder=1)
    # the boundary between the two halves, so the blocks read as blocks
    ax.axvline(split, color=BASE, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
    # the outward end of each error bar: |v| + |e|, NOT |v + e|, which for a negative bar
    # measures the INNER end and silently clips the largest decreases at the panel edge
    lim = float((d.ko_pp.abs() + d.ko_sd.abs()).max()) * 1.18
    ax.set_ylim(-lim, lim)
    ax.set_ylabel("Δ predicted\nediting (pp)", fontsize=PT, linespacing=1.3)
    # what the panel is scored on; the half medians it used to carry are in the README,
    # where the deranged control that makes them uninterpretable sits beside them
    ax.text(0.005, 0.975, note, transform=ax.transAxes, ha="left", va="top",
            fontsize=PT, color=INK2)
    style(ax)

    ax.legend(handles=[Patch(facecolor=NAVY, label="mechanistic pick"),
                       Patch(facecolor=MUTED, label="random gene")],
              loc="upper right", fontsize=PT, handlelength=1.1, labelspacing=0.3)

    ax.set_xticks(x)
    ax.set_xticklabels(d.gene, rotation=90, fontsize=PT)
    # half marked on the tick label as well as the bar, so colour is never the only cue
    for t, m in zip(ax.get_xticklabels(), is_mech):
        t.set_color(NAVY if m else INK2)
    ax.set_xlim(-0.8, len(d) - 0.2)
    ax.tick_params(axis="x", length=0, pad=4)

    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"{stem}.{ext}", dpi=300)
    plt.close(fig)
    print(f"  {FIG.relative_to(ROOT)}/{stem}.png  .svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
