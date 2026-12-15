#!/usr/bin/env python
"""Figure 2a: the abundance arms under two holdout regimes.

The pegRNA groups are partitioned into 5 folds and rotated in both regimes, so the spacer axis is
identical; the regimes differ in whether a cell line is held out as well.

    Spacers                every cell line is in training, so a test row carries an unseen pegRNA
                           in a seen cell line (--spacers-only, 5 folds)
    Spacers and cell type  one cell line is held out too, so a test row is novel on both axes
                           (--novel-spacers, 5 x 5 = 25 folds)

Three bars per regime, one network, identical features throughout; only the abundance columns
differ:

    simple network    no abundance columns
    + N mechanistic   genes with a mechanistic role in prime editing
    + N random        the same number of genes from outside the repair panel

N comes from the results table rather than being written here. The permuted arm is computed in
loco_abundance.py but not drawn.

Error bars are the SD across the five spacer folds, each already averaged over the cell-line
folds.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
TAN = "#c7a062"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
# SURFACE is pure white: these go to Illustrator and into a journal, where an off-white
# canvas prints as a visible grey panel against the page.
GRID, BASE, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"
FONT, PT = "Arial", 8
FIG_H = 3.2
FIG_W = 5.0          # two regimes x three bars; drawn at printed size, like the rest
plt.rcParams.update({
    # Type 42 (TrueType) rather than matplotlib's default Type 3. Both are vector, but Type 3
    # glyphs are inline charprocs: most journals reject them outright, text is awkward to select
    # or re-edit in Illustrator, and the font is not properly embedded.
    "pdf.fonttype": 42, "ps.fonttype": 42,
    # SVG: "none" leaves every label as a <text> element naming Arial, so Illustrator opens it
    # as live, editable, re-settable type. The default, "path", converts text to outlines --
    # vector, but no longer text: you cannot fix a typo or restyle a label.
    "svg.fonttype": "none",
    "font.family": "sans-serif", "font.sans-serif": [FONT], "font.size": PT,
    "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT,
    "mathtext.bf": FONT, "mathtext.default": "regular",
    "axes.titlesize": PT, "axes.labelsize": PT,
    "xtick.labelsize": PT, "ytick.labelsize": PT, "legend.fontsize": PT,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": BASE,
    "axes.labelcolor": INK2, "axes.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "text.color": INK,
    "savefig.facecolor": SURFACE, "legend.frameon": False,
})

READOUT = "unseen"      # Spearman rho over whatever that regime's test set is

# (results file, axis label). The labels name only WHAT was held out; the axis title supplies the
# verb and the y label says the rho is measured on those held-out rows, so nothing is lost.
REGIMES = [("loco_abundance_spacers.csv", "Spacers"),
           ("loco_abundance_novel.csv",   "Spacers and cell type")]

# One coloured bar and three greys. Tan is the in-house network's slot and marks the only arm whose
# columns were chosen for a reason; the controls step down in luminance, so they stay separable in
# greyscale and to a colour-blind reader without relying on hue.
def series(arms):
    """(arm name, label, face, edge, solid) for the three drawn bars, named from the table."""
    mech = next(a for a in arms if a.endswith("important"))
    rand = next(a for a in arms if a.endswith("random"))
    n = mech.split()[0]
    return [("none", "simple neural network, no abundances", MUTED, MUTED, True),
            (mech,   f"+ {n} mechanistic abundances",         TAN,   TAN,   True),
            (rand,   f"+ {n} random abundances",              BASE,  BASE,  True)]


def main() -> int:
    frames = [pd.read_csv(RES / f) for f, _ in REGIMES]
    bars = series(frames[0].arm.unique())
    x = np.arange(len(REGIMES))
    w = 0.26

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    fig.subplots_adjust(left=0.115, right=0.995, top=0.97, bottom=0.175)

    for k, (arm, lab, face, edge, solid) in enumerate(bars):
        # mean over that regime's folds; the error bar is the spread across the five spacer folds,
        # each already averaged over whatever cell-line folds the regime has
        per_fold = [d[d.arm == arm].groupby("rep")[READOUT].mean() for d in frames]
        vals = np.array([m.mean() for m in per_fold])
        errs = np.array([m.std() for m in per_fold])
        pos = x + (k - 1) * w
        ax.bar(pos, vals, width=w * 0.88, color=face, edgecolor=edge,
               linewidth=0 if solid else 1.3, label=lab.replace("\n", " "), zorder=2)
        ax.errorbar(pos, vals, yerr=errs, fmt="none", ecolor=INK2, elinewidth=1.1,
                    capsize=3, zorder=3)
        for p, v, e in zip(pos, vals, errs):
            ax.text(p, v + e + 0.007, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=PT, color=INK2)

    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in REGIMES], fontsize=PT, color=INK2, linespacing=1.4)
    ax.set_xlabel("held out from training", labelpad=7)
    ax.set_ylabel("Spearman ρ on the held-out rows")
    ax.set_ylim(0, 0.56)
    ax.set_xlim(-0.56, len(REGIMES) - 0.44)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color(BASE); ax.spines["bottom"].set_color(BASE)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.legend(loc="upper left", fontsize=PT, handlelength=1.1, handletextpad=0.5,
              labelspacing=0.35, borderaxespad=0.2)
    # No title or standfirst on the figure itself: the caption carries what the groups mean, and
    # every text element here is then Arial at PT, like the other figures.
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"fig2a_abundance_effect.{ext}", dpi=300)
    plt.close(fig)
    print(f"  {FIG.relative_to(ROOT)}/fig2a_abundance_effect.png  .svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
