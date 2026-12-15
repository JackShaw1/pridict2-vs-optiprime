#!/usr/bin/env python
"""Train the pegRNA network with and without a cell-type abundance vector. Both groups of
figure 2a come from this script, run twice.

Arms, at load_panel()'s default width:
    none            no abundance columns
    10 important    genes with a mechanistic role in prime editing
    10 random       genes from outside the repair panel, at equal width
    20 combined     both halves

Each panel named in PERMUTE also gets a `... permuted` arm: the same training vectors, deranged
among the training cell lines so no line is paired with its own. The held-out line keeps its true
vector in both arms.

Holdout modes:
    default          one cell line held out in turn, all pegRNA groups in training
    --novel-spacers  the held-out line intersected with a held-out spacer fold, so a test row is
                     novel on both axes. Rows in neither set are dropped.
    --spacers-only   no cell line held out; only the spacer fold is withheld
    --with-editor    append a one-hot editor block to the base input of every arm

Columns written per fold:
    unseen            Spearman rho on the held-out cell line's rows
    unseen_within     the same rows scored within cell line
    indomain          rho computed within each training cell line and averaged over them
    indomain_pooled   one rho over the same rows pooled across them

Writes results/loco_abundance.csv; --novel-spacers, --spacers-only and --with-editor add the
suffixes _novel, _spacers and _editor. Figure 2a reads the _spacers and _novel pair.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pegrna_mlp import MLP, features, fit, pred, logit
from abundance_panel import load_deepprime, load_panel

ROOT = Path(__file__).resolve().parent.parent

SEEDS, EPOCHS, PAT, BATCH = 2, 120, 12, 256
REPEATS = 4            # master seeds; the SD across them is the error bar
VAL_FRAC, DEV_FRAC = 0.15, 0.15    # of training GROUPS: early stopping, and in-domain scoring


def zmat(df: pd.DataFrame, fit_lines) -> dict:
    """log1p nTPM, z-scored on the FIT cell lines only.

    mu/sd come from the training lines alone, so the held-out line's expression never informs the
    scale every arm is encoded on.
    """
    ab = {c: np.log1p(df[c].to_numpy(float)) for c in df.columns if c not in ("gene", "ensembl")}
    M = np.vstack([ab[c] for c in fit_lines])
    mu, sd = M.mean(0), M.std(0) + 1e-6
    return {c: ((ab[c] - mu) / sd).astype(np.float32) for c in ab}


def derange(names, seed):
    """A permutation of `names` with no fixed point."""
    rng = np.random.default_rng(seed)
    n = len(names)
    while True:
        p = rng.permutation(n)
        if not any(p[i] == i for i in range(n)):
            return {names[i]: names[p[i]] for i in range(n)}


def split_groups(groups, seed):
    """Partition the training GROUPS into fit / early-stopping / in-domain-scoring."""
    uniq = pd.unique(groups)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    n_val = max(1, int(round(VAL_FRAC * len(uniq))))
    n_dev = max(1, int(round(DEV_FRAC * len(uniq))))
    val, dev = set(perm[:n_val]), set(perm[n_val:n_val + n_dev])
    in_val = np.array([g in val for g in groups])
    in_dev = np.array([g in dev for g in groups])
    return ~(in_val | in_dev), in_val, in_dev


def permute_names(panels):
    """Panels that also get a deranged twin: the mechanistic one and the combined one."""
    return (list(panels)[0], list(panels)[2])

SPACER_FOLDS = 5       # under --novel-spacers the pegRNA groups are partitioned into this many
MIN_TEST = 100         # a fold with fewer test rows than this is not worth a Spearman


def build_panels(panel, important, randoms) -> dict:
    """The abundance panels compared, each a frame of gene x cell-line nTPM."""
    ni, nr = len(important), len(randoms)
    panels = {
        f"{ni} important": panel[panel.gene.isin(important)].reset_index(drop=True),
        f"{nr} random": panel[panel.gene.isin(randoms)].reset_index(drop=True),
        f"{ni + nr} combined": panel.reset_index(drop=True),
    }
    for name, df in panels.items():
        print(f"  {name:<16} {len(df):>3} genes   {' '.join(df.gene)}")
    return panels


def within_line_rho(pred_vals, meas, lines) -> float:
    """Mean Spearman rho computed within each cell line, never pooled across them."""
    out = []
    for c in pd.unique(lines):
        m = lines == c
        if m.sum() >= 20:
            r = stats.spearmanr(pred_vals[m], meas[m]).statistic
            if np.isfinite(r):
                out.append(float(r))
    return float(np.mean(out)) if out else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-editor", action="store_true",
                    help="append a one-hot editor block to the base input of every arm")
    ap.add_argument("--novel-spacers", action="store_true",
                    help="hold out pegRNA groups as well as the cell line, so test rows are "
                         "novel on both axes")
    ap.add_argument("--spacers-only", action="store_true",
                    help="hold out ONLY pegRNA groups; every cell line stays in training")
    args = ap.parse_args()
    torch.set_num_threads(6)
    t0 = time.time()
    tr = load_deepprime(subs_only=True)
    panel, important, random10 = load_panel()
    panels = build_panels(panel, important, random10)
    PERMUTE = permute_names(panels)
    arm_names = ["none"] + list(panels) + [f"{n} permuted" for n in PERMUTE]

    Xb = features(tr).astype(np.float32)
    if args.with_editor:
        ed = pd.get_dummies(tr.editor).astype(np.float32)
        Xb = np.hstack([Xb, ed.to_numpy()])
        print(f"base input + one-hot editor ({ed.shape[1]} columns: {', '.join(ed.columns)})")
    y = logit(tr.measured.to_numpy(float))
    meas = tr.measured.to_numpy(float)
    cells = tr.cell_line.to_numpy()
    groups = tr.group.to_numpy()
    lines = sorted(set(cells))

    if args.spacers_only:
        args.novel_spacers = True       # the spacer partition is the holdout in this mode

    uniq_groups = pd.unique(groups)
    n_rep = REPEATS
    if args.novel_spacers:
        # The pegRNA groups are partitioned ONCE into SPACER_FOLDS folds and rotated, so every
        # group is a test group exactly once and the spacer axis is genuine k-fold rather than a
        # resampled subset. The partition is shared across held-out cell lines, which makes the
        # five cell-line folds directly comparable to each other.
        gperm = np.random.default_rng(4242).permutation(uniq_groups)
        fold_of = {g: i % SPACER_FOLDS for i, g in enumerate(gperm)}
        gfold = np.array([fold_of[g] for g in groups])
        n_rep = SPACER_FOLDS
        what = ("test = held-out SPACER FOLD only, every cell line in training"
                if args.spacers_only else
                f"test = held-out LINE x held-out SPACER FOLD, "
                f"{len(lines)} x {SPACER_FOLDS} = {len(lines) * SPACER_FOLDS} folds")
        print(f"{len(uniq_groups)} pegRNA groups in {SPACER_FOLDS} folds, rotated; {what}")

    # In --spacers-only there is no held-out line: one pass, every line in training throughout.
    held_lines = [None] if args.spacers_only else lines

    rows = []
    for held_i, held in enumerate(held_lines):
        fit_lines = lines if held is None else [c for c in lines if c != held]
        # z-scales are per panel and per fold: each is fitted on that fold's four training lines
        zs = {name: zmat(df, fit_lines) for name, df in panels.items()}

        for rep in range(n_rep):
            # a different derangement of the four training lines per repeat, so the result is not
            # an artefact of one particular mispairing
            pmap = derange(fit_lines, seed=1000 * (rep + 1) + held_i)

            if args.spacers_only:
                in_novel = gfold == rep
                te, tr_mask = in_novel, ~in_novel         # only the spacers are new
            elif args.novel_spacers:
                in_novel = gfold == rep
                te = (cells == held) & in_novel           # unseen line AND unseen spacers
                tr_mask = (cells != held) & ~in_novel     # both axes held out at once
            else:
                te = cells == held
                tr_mask = ~te
            if te.sum() < MIN_TEST:
                print(f"  {held:<11} rep{rep} skipped: only {int(te.sum())} test rows", flush=True)
                continue

            def block(mapping, mask):
                return np.vstack([mapping[c] for c in cells[mask]])

            def with_block(mapping):
                return (np.hstack([Xb[tr_mask], block(mapping, tr_mask)]),
                        np.hstack([Xb[te], block(mapping, te)]))

            arms = {"none": (Xb[tr_mask], Xb[te])}
            for name, z in zs.items():
                arms[name] = with_block({c: z[c] for c in lines})
            for name in PERMUTE:
                z = zs[name]
                perm = {c: z[pmap[c]] for c in fit_lines}
                if held is not None:
                    perm[held] = z[held]    # the held-out line keeps its own vector in BOTH arms
                arms[f"{name} permuted"] = with_block(perm)

            g_tr = groups[tr_mask]
            fit_m, val_m, dev_m = split_groups(g_tr, seed=7000 + rep)
            y_tr, y_te = y[tr_mask], y[te]
            cells_tr, meas_tr = cells[tr_mask], meas[tr_mask]

            for arm, (Xtr, Xte) in arms.items():
                ens = [fit(MLP(Xtr.shape[1]), Xtr[fit_m], y_tr[fit_m], Xtr[val_m], y_tr[val_m],
                           seed=rep * 100 + s, epochs=EPOCHS, patience=PAT, batch=BATCH)
                       for s in range(SEEDS)]
                p_unseen = np.mean([pred(m, Xte) for m in ens], axis=0)
                p_dev = np.mean([pred(m, Xtr[dev_m]) for m in ens], axis=0)
                rec = dict(
                    held_out="(none)" if held is None else held, rep=rep, arm=arm,
                    n_test=int(te.sum()), n_fit=int(fit_m.sum()),
                    # pooled over the test rows; in LOCO mode they are one cell line, so the two
                    # agree there and differ only in --spacers-only, where the test set spans five
                    unseen=float(stats.spearmanr(p_unseen, meas[te]).statistic),
                    unseen_within=within_line_rho(p_unseen, meas[te], cells[te]),
                    indomain=within_line_rho(p_dev, meas_tr[dev_m], cells_tr[dev_m]),
                    indomain_pooled=float(stats.spearmanr(p_dev, meas_tr[dev_m]).statistic),
                )
                rows.append(rec)
                print(f"  {rec['held_out']:<11} rep{rep} {arm:<12} unseen {rec['unseen']:+.3f}"
                      f"   in-domain within {rec['indomain']:+.3f} pooled "
                      f"{rec['indomain_pooled']:+.3f}   [{time.time() - t0:5.0f}s]", flush=True)

    out = pd.DataFrame(rows)
    tag = "".join(["_editor" if args.with_editor else "",
                   "_spacers" if args.spacers_only else
                   "_novel" if args.novel_spacers else ""])
    dest = ROOT / "results" / f"loco_abundance{tag}.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)

    scope = "the held-out spacer folds" if args.spacers_only else "the five held-out cell lines"
    print(f"\nmean over {scope} (SD across spacer folds in brackets):")
    print(f"  {'arm':<22}{'unseen':>18}{'unseen within':>18}"
          f"{'in-dom within':>18}{'in-dom pooled':>18}")
    for arm in arm_names:
        a = out[out.arm == arm]
        cols = [a.groupby("rep")[c].mean()
                for c in ("unseen", "unseen_within", "indomain", "indomain_pooled")]
        line = f"  {arm:<22}"
        for c in cols:
            line += f"{c.mean():>+11.3f} ({c.std():.3f})"
        print(line)

    print("\nper held-out cell line, `unseen` rho, averaged over spacer folds:")
    piv = out.pivot_table(index="held_out", columns="arm", values="unseen")
    piv = piv[arm_names]
    # the two differences the experiment exists to measure, per held-out line
    mech, rand, comb = list(panels)
    piv["mechanistic − random"] = piv[mech] - piv[rand]
    piv["combined: real − permuted"] = piv[comb] - piv[f"{comb} permuted"]
    print(piv.round(3).to_string())

    # ...and the same two as paired tests over the 20 (line, seed) units
    print()
    for a, b, label in ((mech, rand, f"{mech} vs {rand}"),
                        (mech, f"{mech} permuted", f"{mech}: real vs deranged"),
                        (comb, f"{comb} permuted", f"{comb}: real vs deranged"),
                        (mech, "none", f"{mech} vs no abundance")):
        for col, what in (("unseen", "unseen"), ("unseen_within", "unseen within-line"),
                          ("indomain", "in-domain within-line")):
            x = out[out.arm == a].set_index(["held_out", "rep"])[col]
            z = out[out.arm == b].set_index(["held_out", "rep"])[col]
            d = (x - z).dropna()
            t = stats.wilcoxon(d) if len(d) > 5 else None
            print(f"  {label:<34} {what:<22} Δ {d.mean():+.4f}"
                  + (f"   Wilcoxon p={t.pvalue:.3f}  (n={len(d)})" if t else ""))
    print(f"\nwrote {dest.relative_to(ROOT)}   ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
