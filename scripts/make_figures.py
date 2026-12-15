#!/usr/bin/env python
"""Figure 1: rank accuracy by context.

Three panels on one context axis: rank accuracy for the three models; the OptiPrime minus
PRIDICT2.0 difference with its paired bootstrap CI; and the number of distinct protospacers each
context spans. The neural network bar is CV-D, trained per context on that context's own rows.
Koeppel's contexts are scored per locus and averaged, the others pooled; each axis label names
which applies.

Figures 2a and 2b are drawn by plot_abundance_effect.py and plot_gene_ko.py.

Style, shared with those two: Arial at 8 pt for every text element, embedded as Type 42, with
nothing set in a second size. SVG keeps its text as text (svg.fonttype none). No gridlines and no
on-figure titles. All three are saved on a fixed canvas H_FIG inches tall, so their heights match
and only their widths differ. Four categorical slots in fixed order: stone blue PRIDICT2.0, teal
OptiPrime, purple (unused here), tan the neural network. Colour follows the entity, so a model
keeps its slot whether or not the others appear.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = RES / "figures"

# Every figure is drawn at the size it is meant to be printed at -- nothing is gained by drawing
# one large and letting the journal shrink it, which is what turned the old 13.5 in canvases into
# 5 pt type on the page. Shared height, so the four sit together; width per figure is whatever its
# axis needs.
# Figures 2 and 3 keep the 3.6 in height the pair has always had. This one is taller by exactly
# the panel that was folded into it: its other two panels, its label block and its margins are
# unchanged, so the bars and the context labels are the same size on the page as before.
H_FIG = 5.5
W_FIG = 7.8          # see fig_per_context: the context labels set this, not taste
NAVY, TEAL, PURPLE, TAN = "#2b5783", "#1f8f88", "#7d58ad", "#c7a062"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
# SURFACE is pure white: these go to Illustrator and into a journal, where an off-white
# canvas prints as a visible grey panel against the page. The open markers in figure 1
# are filled with SURFACE too, so they stay true holes rather than near-white discs.
GRID, BASE, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"

FONT, PT = "Arial", 8
plt.rcParams.update({
    # Arial at 8 pt for every text element, including any mathtext, with no silent fallback to
    # another family: matplotlib resolves this to /System/Library/Fonts/Supplemental/Arial.ttf.
    "font.family": "sans-serif", "font.sans-serif": [FONT], "font.size": PT,
    # Type 42 (TrueType) rather than matplotlib's default Type 3. Both are vector, but Type 3
    # glyphs are inline charprocs: most journals reject them outright, text is awkward to select
    # or re-edit in Illustrator, and the font is not properly embedded.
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

ORDER = ["Koeppel HEK293T", "Koeppel HAP1", "Koeppel HAP1dMLH1",
         "Herger HAP1 PEmax", "Herger HAP1 PEmax+MLH1dn", "Herger HAP1 SMARCB1 +MLH1dn",
         "Cirincione K562 PEmax", "Cirincione K562 PEmaxKO"]
# Figure 1's axis carries the four facts that define a context: study, cell line, editor, and
# whether editing is read at the native locus or at a pegRNA-coupled copy. The two Herger MLH1
# contexts differ from the SMARCB1 one only by target gene, so that is named too. Publication
# years are not here, and nor is the separator before Herger's target gene: at 8 pt no line may
# run past about 14 characters without overrunning its 0.85 in column into the neighbouring
# label, and the year belongs in the caption anyway.
FULL = {
    "Koeppel HEK293T":             "Koeppel\nHEK293T\nPE2\nendogenous",
    "Koeppel HAP1":                "Koeppel\nHAP1\nPE2\nendogenous",
    "Koeppel HAP1dMLH1":           "Koeppel\nHAP1 ΔMLH1\nPE2\nendogenous",
    "Herger HAP1 PEmax":           "Herger MLH1\nHAP1\nPEmax\nself-targeting",
    "Herger HAP1 PEmax+MLH1dn":    "Herger MLH1\nHAP1\nPEmax+MLH1dn\nself-targeting",
    "Herger HAP1 SMARCB1 +MLH1dn": "Herger SMARCB1\nHAP1\nPEmax+MLH1dn\nself-targeting",
    "Cirincione K562 PEmax":       "Cirincione\nK562\nPEmax\nself-targeting",
    "Cirincione K562 PEmaxKO":     "Cirincione\nK562 ΔMLH1\nPEmax\nself-targeting",
}


def style(ax, xgrid=False, ygrid=True):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(BASE)
    ax.spines["bottom"].set_color(BASE)
    ax.set_axisbelow(True)
    if xgrid:
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)


def save(fig, name):
    # Saved on the figure's own canvas rather than a tight crop: a tight bbox trims to whatever
    # the content happens to occupy, which would leave the two figures different heights. Margins
    # are set per figure instead, so H_FIG inches is the exact output height.
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print(f"  {FIG.relative_to(ROOT)}/{name}.png  .svg")


def rho_note(row) -> str:
    """One line saying how this context's rho was formed: averaged over loci, or pooled."""
    # the number of loci is the lower panel's whole job, so it is not repeated here
    if row.get("rho_mode") == "locus-averaged":
        return "ρ per locus"
    return "ρ pooled"


def fig_per_context(per: pd.DataFrame, h2h: pd.DataFrame):
    """Three stacked panels sharing one context axis.

      upper   rank accuracy, three models
      middle  the OptiPrime - PRIDICT2.0 difference with its paired bootstrap CI
      lower   how many distinct protospacers the context spans

    Drawn at W_FIG x H_FIG inches, the size it is printed at, with type at PT.
    """
    per = per.set_index("context").loc[ORDER]
    d = h2h[h2h.tier == "B"].set_index("context").loc[ORDER]
    series = [("rho_pridict2_matched", "PRIDICT2.0", NAVY),
              ("rho_optiprime_transfer", "OptiPrime", TEAL),
              ("rho_nn_cvD", "Simple neural network, this context only", TAN)]
    # 0.84, not the usual 0.78: at 8 pt a value label is about 15.5 pt wide and the bar pitch has
    # to clear that, or two near-equal neighbours (0.16/0.17, 0.21/0.21) print into each other
    w = 0.84 / len(series)
    x0 = np.arange(len(ORDER))

    fig, (ax, axd, ax2) = plt.subplots(
        3, 1, figsize=(W_FIG, H_FIG), sharex=True,
        gridspec_kw={"height_ratios": [3.1, 1.6, 0.8], "hspace": 0.17})
    fig.subplots_adjust(left=0.085, right=0.996, top=0.943, bottom=0.175)

    # ---- upper: rank accuracy
    for k, (col, label, colour) in enumerate(series):
        vals = per[col].to_numpy(float)
        x = x0 + (k - (len(series) - 1) / 2) * w
        ax.bar(x, vals, width=w * 0.86, color=colour, label=label, linewidth=0)
        for xi, v in zip(x, vals):
            ax.text(xi, v + (0.025 if v >= 0 else -0.025), f"{v:.2f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=PT, color=INK2)
    # every series here is non-negative, so the axis runs the full 0-1 range of a correlation
    # and the bottom spine is the baseline -- no separate zero line needed
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    ax.set_ylabel("Spearman ρ", fontsize=PT)
    ax.tick_params(labelsize=PT)
    style(ax, ygrid=False)
    ax.legend(loc="upper center", fontsize=PT, ncol=3, bbox_to_anchor=(0.5, 1.085),
              columnspacing=1.4, handlelength=1.0, handletextpad=0.5)

    # ---- middle: the difference, with its uncertainty
    # A polarity chart: position names the direction, fill marks whether the paired bootstrap
    # excludes zero, and a CI spanning zero takes the neutral midpoint.
    axd.axhline(0, color=BASE, linewidth=1.0, zorder=1)
    for i, c in enumerate(ORDER):
        r = d.loc[c]
        solid = r.winner != "tie"
        colour = (TEAL if r.delta > 0 else NAVY) if solid else MUTED
        axd.plot([i, i], [r.d_lo, r.d_hi], color=INK2 if solid else MUTED, linewidth=1.1,
                 solid_capstyle="round", zorder=2)
        axd.scatter([i], [r.delta], s=46, zorder=3, color=colour if solid else SURFACE,
                    edgecolors=colour, linewidths=1.3)
    axd.set_ylim(-0.10, 0.37)
    axd.set_yticks([0.0, 0.2])
    axd.set_ylabel("Δ Spearman ρ", fontsize=PT)
    axd.text(len(ORDER) - 0.5, 0.345, "positive = OptiPrime better", ha="right", va="top",
             fontsize=PT, color=MUTED)
    axd.tick_params(labelsize=PT)
    style(axd, ygrid=False)
    axd.legend(handles=[
        Line2D([], [], marker="o", linestyle="none", markersize=5, markerfacecolor=MUTED,
               markeredgecolor=MUTED, label="CI excludes zero"),
        Line2D([], [], marker="o", linestyle="none", markersize=5, markerfacecolor=SURFACE,
               markeredgecolor=MUTED, markeredgewidth=1.3, label="indistinguishable")],
        loc="upper left", fontsize=PT, handletextpad=0.4, labelspacing=0.3,
        borderaxespad=0.2, ncol=2, columnspacing=1.2)

    # ---- lower: locus breadth
    counts = per["n_spacers"].to_numpy(int)
    ax2.bar(x0, counts, width=0.42, color=MUTED, linewidth=0)
    for xi, c in zip(x0, counts):
        ax2.text(xi, c * 1.45, str(c), ha="center", va="bottom", fontsize=PT, color=INK2)
    # counts span 2 to 548, so a linear axis would hide the two-locus contexts entirely
    ax2.set_yscale("log")
    ax2.set_ylim(1, max(counts) * 6)
    # two decades labelled, not three: at this size three tick labels crowd the panel
    ax2.set_yticks([1, 100])
    ax2.set_yticklabels(["1", "100"])
    ax2.set_ylabel("unique\nspacers", fontsize=PT, linespacing=1.3)
    ax2.tick_params(labelsize=PT)
    style(ax2, ygrid=False)
    ax2.set_xticks(x0)
    # The last line states how that context's rho was formed, because the two recipes answer
    # different questions and the bars must not be read as if they were one. Six lines have to sit
    # inside a 0.85 in column, which is what caps every line at about fourteen characters; these
    # are identifiers to be looked up, not read through.
    ax2.set_xticklabels([f"{FULL[c]}\nn={int(per.loc[c, 'n']):,}\n{rho_note(per.loc[c])}"
                         for c in ORDER],
                        fontsize=PT, color=INK2, linespacing=1.35)
    ax2.set_xlim(-0.6, len(ORDER) - 0.4)
    ax2.tick_params(axis="x", length=0, pad=3)
    save(fig, "fig1_rank_accuracy_by_context")


def main() -> int:
    print("writing figures:")
    fig_per_context(pd.read_csv(RES / "per_context_rho.csv"),
                    pd.read_csv(RES / "head_to_head.csv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
