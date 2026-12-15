#!/usr/bin/env python
"""In-silico knockout: zero each gene's abundance and record the change in predicted editing.

The abundance block the network sees is z-scored, so a knockout is imposed on the raw scale
instead -- nTPM = 0, hence log1p(0) = 0 -- and mapped through the same mu/sd the training table
defined, giving z = -mu/sd. Every other gene keeps its wild-type value. The readout is the median
per-row shift in predicted editing, in percentage points, over the DeepPrime substitution rows.

Columns written per gene:
    ko_pp            median shift under knockout
    ko_permuted_pp   the same network trained with the cell-line labels deranged
    cellline_sd      the gene's spread across the five cell lines
    ko_displacement  the size of the knockout in z units, log1p(nTPM) / sd

pegRNA groups are partitioned into SPACER_FOLDS folds with the same rng seed and rule
loco_abundance.py uses, so this and figure 2a hold out the same spacers; every cell line stays in
training. Each (spacer fold, seed) pair is one unit of the error bar, with a different derangement
per unit. Writes results/gene_ko_simulation.csv.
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
from pegrna_mlp import MLP, features, fit, pred, logit, to_percent
# the same 20-gene panel figure 2a reports, imported rather than restated so the two cannot drift
from abundance_panel import derange_training, load_deepprime, load_panel

ROOT = Path(__file__).resolve().parent.parent

FOLDS, SEEDS, EPOCHS, PAT = 3, 2, 120, 12
SPACER_FOLDS = 5       # pegRNA groups are partitioned into this many and rotated, as in
                       # loco_abundance.py, with the same rng seed
REPEATS = 3            # master seeds per spacer fold; the units below are the error bar
MIN_TEST = 100         # a fold with fewer test rows than this is dropped

# Mismatch repair, called out in the printed summary: the one pathway with a published,
# directional prime-editing phenotype, so it is the only place a mechanistic model predicts a sign.
MMR = {"MLH1", "MLH3", "MSH2", "MSH3", "MSH6", "PMS1", "PMS2", "EXO1"}


def ztransform(df: pd.DataFrame, cells_order):
    """log1p nTPM per cell line, plus the mu/sd that define the training z-scale."""
    ab = {c: np.log1p(df[c].to_numpy(float)) for c in df.columns if c not in ("gene", "ensembl")}
    M = np.vstack([ab[c] for c in cells_order])
    mu, sd = M.mean(0), M.std(0) + 1e-6
    z = {c: ((ab[c] - mu) / sd).astype(np.float32) for c in ab}
    return ab, z, mu, sd


def train_pool(Xtr, y, groups, master):
    """Fit FOLDS x SEEDS models; return them all, to be averaged as one predictor."""
    rng = np.random.default_rng(master)
    uniq = pd.unique(groups)
    fo = {g: i % FOLDS for i, g in enumerate(rng.permutation(uniq))}
    fold = np.array([fo[g] for g in groups])
    models = []
    for f in range(FOLDS):
        te = fold == f
        va = (fold == (f + 1) % FOLDS) & ~te
        trn = ~te & ~va
        models += [fit(MLP(Xtr.shape[1]), Xtr[trn], y[trn], Xtr[va], y[va],
                       seed=master * 1000 + f * 10 + s, epochs=EPOCHS, patience=PAT, batch=256)
                   for s in range(SEEDS)]
    return models


def predict_pct(models, X):
    return to_percent(np.mean([pred(m, X) for m in models], axis=0))


def main() -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    torch.set_num_threads(6)
    t0 = time.time()

    tr = load_deepprime(subs_only=True)
    # the same panel figure 2a's experiment uses, imported rather than restated
    panel, important, random10 = load_panel()
    genes = panel.gene.tolist()
    cells = tr.cell_line.to_numpy()
    order = sorted(set(cells))
    ab, z, mu, sd = ztransform(panel, order)
    print(f"{len(genes)} genes x {len(order)} cell lines ({', '.join(order)})")

    Xb = features(tr).astype(np.float32)
    y = logit(tr.measured.to_numpy(float))
    groups = tr.group.to_numpy()

    def encode(fit_lines, seed=0):
        """(z map, raw-log map, deranged z map, deranged raw-log map, mu, sd) for one fold.

        mu/sd come from fit_lines alone, so the held-out line's expression never informs the
        scale the knockout is measured on. The derangement covers fit_lines only, as in
        loco_abundance.py, so the test rows receive the same vector in both arms.
        """
        a, zz, m, sdv = ztransform(panel, fit_lines)
        pm = derange_training(fit_lines, seed=seed)
        zp = {c: zz[pm[c]] for c in fit_lines}
        ap_ = {c: a[pm[c]] for c in fit_lines}
        for c in order:                            # lines outside the derangement keep their own
            zp.setdefault(c, zz[c]); ap_.setdefault(c, a[c])
        return a, zz, zp, ap_, m, sdv, pm

    def ko_value(base_log, g_idx, m, sdv):
        """Wild-type log1p vector with gene g_idx set to log1p(0) = 0, on the fold's z-scale."""
        v = base_log.copy()
        v[g_idx] = 0.0
        return float(((v - m) / sdv)[g_idx])

    # One partition of the pegRNA groups, shared with figure 2a: same rng seed, same rule, so
    # "held out" means the same spacers in both figures.
    uniq_groups = pd.unique(groups)
    gperm = np.random.default_rng(4242).permutation(uniq_groups)
    fold_of = {g: i % SPACER_FOLDS for i, g in enumerate(gperm)}
    gfold = np.array([fold_of[g] for g in groups])

    # Every cell line is in training throughout; only the spacers are new.
    units = [(sf, rep) for sf in range(SPACER_FOLDS) for rep in range(REPEATS)]
    print(f"{len(uniq_groups)} pegRNA groups in {SPACER_FOLDS} folds, rotated; test = held-out "
          f"SPACER FOLD, all {len(order)} cell lines in training; "
          f"{SPACER_FOLDS} x {REPEATS} seeds = {len(units)} units")

    got = {"real": [], "permuted": []}            # the error bar is the spread over these
    for u, (sf, rep) in enumerate(units):
        te = gfold == sf                          # unseen pegRNAs, in cell lines the net knows
        trm = gfold != sf
        if te.sum() < MIN_TEST:
            print(f"  spacer fold {sf + 1} skipped: {int(te.sum())} test rows", flush=True)
            continue
        # a different derangement per unit
        a_, z_, zp_, ap_, m_, sd_, pm = encode(order, seed=u)
        for arm, zmap, abmap in (("real", z_, a_), ("permuted", zp_, ap_)):
            A = np.vstack([zmap[c] for c in cells]).astype(np.float32)
            X = np.hstack([Xb, A]).astype(np.float32)
            models = train_pool(X[trm], y[trm], groups[trm], master=u + 1)
            base = predict_pct(models, X[te])
            shifts = np.zeros(len(genes))
            for gi in range(len(genes)):
                Ako = A[te].copy()                # every row keeps its line, that one gene zeroed
                Ako[:, gi] = np.array([ko_value(abmap[c], gi, m_, sd_) for c in cells[te]],
                                      dtype=np.float32)
                Xko = np.hstack([Xb[te], Ako]).astype(np.float32)
                shifts[gi] = np.median(predict_pct(models, Xko) - base)
            got[arm].append(shifts)
        print(f"  spacer fold {sf + 1}/{SPACER_FOLDS} seed {rep + 1}/{REPEATS} done  "
              f"({int(te.sum())} test rows, {time.time() - t0:.0f}s)", flush=True)

    out = {k: np.vstack(v) for k, v in got.items()}
    print(f"{len(out['real'])} units kept of {len(units)}")

    d_ind, n_ind = out["real"], out["permuted"]
    M = np.vstack([ab[c] for c in order])          # log1p nTPM, all five cell lines
    res = pd.DataFrame({
        "gene": genes,
        "half": ["mechanistic" if g in important else "random" for g in genes],
        "pathway": ["MMR" if g in MMR else "other" for g in genes],
        "ko_pp": d_ind.mean(0), "ko_sd": d_ind.std(0),
        "ko_permuted_pp": n_ind.mean(0), "ko_permuted_sd": n_ind.std(0),
        "cellline_sd": M.std(0),                   # spread across the five cell lines
        # The SIZE of the knockout in the network's own input units. Zeroing a gene sends
        # log1p(nTPM) -> 0, so the z-displacement is log1p(nTPM)/sd -- which is NOT equalised by
        # the z-scoring (that normalises the baseline, not the intervention). It spans ~70-fold
        # across the panel, so it is the covariate any "is this biology?" test has to control.
        "ko_displacement": M.mean(0) / M.std(0),
        "ntpm_mean": panel[order].to_numpy(float).mean(1),
    }).sort_values("ko_pp", ascending=False).reset_index(drop=True)
    res["direction"] = np.where(res.ko_pp > 0, "increases editing", "decreases editing")
    dest = ROOT / "results" / "gene_ko_simulation.csv"
    res.to_csv(dest, index=False)

    print("\n" + "=" * 92)
    print("IN-SILICO KNOCKOUT (nTPM -> 0), on held-out spacers with every cell line in training; "
          "positive = knockout raises predicted editing")
    print("=" * 92)
    print(f"{'gene':<10}{'half':<13}{'Δ pred (pp)':>14}{'permuted':>12}{'|real|/|perm|':>15}")
    for _, r in res.iterrows():
        ratio = abs(r.ko_pp) / max(abs(r.ko_permuted_pp), 1e-9)
        print(f"{r.gene:<10}{r.half:<13}{r.ko_pp:>+10.4f}±{r.ko_sd:.4f}"
              f"{r.ko_permuted_pp:>+12.4f}{ratio:>15.2f}")
    rho = stats.spearmanr(res.ko_pp.abs(), res.cellline_sd).statistic
    print(f"\n|knockout effect| vs spread across cell lines: Spearman rho {rho:+.3f}")
    print(f"median |real| {res.ko_pp.abs().median():.4f} pp   vs   "
          f"median |permuted| {res.ko_permuted_pp.abs().median():.4f} pp")
    mmr = res[res.pathway == "MMR"]
    print(f"MMR genes raising predicted editing: {int((mmr.ko_pp > 0).sum())} of {len(mmr)}")
    # The comparison the random half exists for: do the mechanistic genes move the model more?
    # Run on BOTH arms. In the deranged arm there is no biology left to find, so any separation
    # there is the floor the real arm has to beat -- and it does not.
    for col, name in (("ko_pp", "real"), ("ko_permuted_pp", "deranged")):
        a = res.loc[res.half == "mechanistic", col].abs()
        b = res.loc[res.half == "random", col].abs()
        u = stats.mannwhitneyu(a, b, alternative="two-sided")
        print(f"{name:<9} median |Δ|  mechanistic {a.median():.4f} pp   random {b.median():.4f} pp"
              f"   ({a.median() / max(b.median(), 1e-9):.1f}x)   Mann-Whitney p={u.pvalue:.3f}")
    # why: repair and replication genes are simply more abundant, and the knockout displacement in
    # z units is log1p(nTPM)/sd, so they are pushed further whatever the network learned
    lg = np.log1p(res.ntpm_mean)
    print(f"mean log1p(nTPM)  mechanistic {lg[res.half == 'mechanistic'].mean():.2f}   "
          f"random {lg[res.half == 'random'].mean():.2f}      "
          f"|Δ| vs log1p(nTPM): real rho {stats.spearmanr(res.ko_pp.abs(), lg).statistic:+.3f}, "
          f"deranged rho {stats.spearmanr(res.ko_permuted_pp.abs(), lg).statistic:+.3f}")
    # Regress |delta| on knockout displacement and a mechanistic/random indicator, in each arm.
    disp = res.ko_displacement.to_numpy(float)
    mech = (res.half == "mechanistic").to_numpy(float)
    X = np.column_stack([np.ones(len(res)), disp, mech])
    dof = len(res) - X.shape[1]
    inv = np.linalg.inv(X.T @ X)
    print("\npartial effect of 'mechanistic' on |delta|, controlling for knockout displacement:")
    for col, name in (("ko_pp", "real"), ("ko_permuted_pp", "deranged")):
        v = res[col].abs().to_numpy(float)
        beta, *_ = np.linalg.lstsq(X, v, rcond=None)
        r = v - X @ beta
        se = float(np.sqrt(np.sum(r ** 2) / dof * inv[2, 2]))
        tstat = beta[2] / se
        pv = 2 * (1 - stats.t.cdf(abs(tstat), dof))
        print(f"  {name:<9} beta(mechanistic) {beta[2]:+.4f} pp   t {tstat:+.2f}   p {pv:.3f}"
              f"   [beta(displacement) {beta[1]:+.4f}]")
    print(f"  displacement spans {disp.min():.1f}-{disp.max():.1f} z-units "
          f"(mechanistic mean {disp[mech == 1].mean():.1f}, random {disp[mech == 0].mean():.1f}): "
          f"the halves are\n  perturbed by very different amounts, which is the whole confound.")
    print("  n = %d genes, and the abundance block has rank <= 4 across five cell lines, so\n"
          "  individual gene rankings are identifiable only up to that collinearity." % len(res))

    top = res.reindex(res.ko_pp.abs().sort_values(ascending=False).index).head(10)
    print(f"mechanistic genes among the 10 largest |Δ|: "
          f"{int((top.half == 'mechanistic').sum())} of 10")
    print(f"\nwall {time.time() - t0:.0f}s -> {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
