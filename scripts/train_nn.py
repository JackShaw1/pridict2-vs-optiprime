#!/usr/bin/env python
"""Train the pegRNA MLP on the benchmark measurements and write out-of-fold predictions.

The model is the shared one in pegrna_mlp.py. Spearman rho is computed within each context.

Cross-validation schemes, all holding groups out whole:

    CV-A  groups held out across every context of the dataset they belong to, so a pegRNA measured
          in two contexts is never split between train and test. The group is the inserted
          sequence for koeppel2023 and the protospacer for herger2025 and cirincione2025. Groups
          are dealt round-robin into 5 folds within each dataset, so every fold spans all three
          papers.
    CV-B  train on two datasets, predict the third. No row from the held-out paper is seen.
    CV-C  one independent 5-fold run per context, trained on that context's own rows and nothing
          else: 8 contexts x 5 folds = 40 networks, one per fold rather than a seed ensemble.
    CV-D  identical to CV-C -- same folds, same seeds, one network per fold -- plus the 11
          engineered design features from pegrna_mlp.TAB_NAMES, written to its own column so the
          two are directly comparable. Figure 1 reports CV-D.

One-hot inputs are fed unscaled.
"""
from __future__ import annotations

import argparse

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pegrna_mlp import MLP, encode, fit, logit, pred, tabular, to_percent

ROOT = Path(__file__).resolve().parent.parent
N_SEEDS = 5
N_FOLDS = 5

def group_key(frame: pd.DataFrame) -> pd.Series:
    """What is held out: the thing that varies within each screen (see module docstring)."""
    keys = []
    for _, r in frame.iterrows():
        if r["dataset"] == "koeppel2023":
            keys.append(f"koeppel:{str(r['alt']).upper()}")       # the inserted sequence
        else:
            keys.append(f"{r['dataset']}:{r['spacer_dna']}")      # the protospacer
    return pd.Series(keys, index=frame.index)

def deal_folds(frame: pd.DataFrame, groups: pd.Series, n_folds: int, seed: int = 7) -> np.ndarray:
    """Round-robin whole groups into folds, separately per dataset, so folds span all papers."""
    fold = np.full(len(frame), -1, dtype=int)
    rng = np.random.default_rng(seed)
    for dataset in sorted(frame["dataset"].unique()):
        mask = (frame["dataset"] == dataset).to_numpy()
        gs = sorted(groups[mask].unique())
        order = rng.permutation(len(gs))
        assign = {gs[g]: i % n_folds for i, g in enumerate(order)}
        fold[mask] = groups[mask].map(assign).to_numpy()
    assert (fold >= 0).all()
    return fold

def run_fold(x_tr, y_tr, x_te, groups_tr, seed_base: int, n_seeds: int = N_SEEDS,
             n_tab: int = 0) -> dict:
    """Fit the MLP + baselines on one fold; return a dict of test predictions.

    n_seeds averages that many random initialisations into one prediction.  CV-A and CV-B
    pass the default; CV-C passes 1, so each of its 40 fold-models is a single network.
    """
    # Standardise ONLY the trailing tabular block, and only on training rows. The one-hot
    # columns stay raw (see module docstring); the tabular ones span lengths, GC fractions
    # and melting temperatures, so without this the Tm columns would dominate the gradient.
    if n_tab:
        k = x_tr.shape[1] - n_tab
        mu, sd = x_tr[:, k:].mean(0), x_tr[:, k:].std(0) + 1e-6
        x_tr, x_te = x_tr.copy(), x_te.copy()
        x_tr[:, k:] = (x_tr[:, k:] - mu) / sd
        x_te[:, k:] = (x_te[:, k:] - mu) / sd

    # inner validation split: hold out ~20% of the TRAINING groups for early stopping
    uniq = sorted(pd.unique(groups_tr))
    rng = np.random.default_rng(seed_base)
    n_va = max(1, int(round(0.2 * len(uniq))))
    va_groups = set(rng.choice(uniq, size=n_va, replace=False))
    va_mask = np.asarray([g in va_groups for g in groups_tr])
    if va_mask.all() or not va_mask.any():          # degenerate; fall back to a row split
        va_mask = rng.random(len(x_tr)) < 0.2

    preds = {}
    ens = []
    for s in range(n_seeds):
        model = fit(MLP(x_tr.shape[1]), x_tr[~va_mask], y_tr[~va_mask],
                    x_tr[va_mask], y_tr[va_mask], seed=seed_base * 100 + s)
        ens.append(pred(model, x_te))
    preds["nn"] = np.mean(ens, axis=0)
    return preds

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/nn_oof_predictions.csv")
    args = ap.parse_args()

    torch.set_num_threads(4)
    frame = pd.read_csv(ROOT / "data" / "processed" / "benchmark.csv.gz",
                        keep_default_na=False, na_values=[""])
    frame = frame.reset_index(drop=True)
    keep = np.isfinite(frame["measured"].to_numpy(float))
    frame = frame[keep].reset_index(drop=True)

    X, widths = encode(frame)
    y = logit(frame["measured"].to_numpy(float))
    groups = group_key(frame)

    print(f"rows {len(frame)}   one-hot inputs {X.shape[1]} "
          f"(spacer {widths[0]} + PBS {widths[1]} + RTT {widths[2]} nt x 4)   "
          f"groups {groups.nunique()}")
    print("groups per dataset:",
          {d: groups[frame['dataset'] == d].nunique() for d in frame['dataset'].unique()})

    models = ["nn"]
    out = frame[["row_id", "dataset", "context_id", "measured"]].copy()
    out["group"] = groups.to_numpy()

    # ---------------- CV-A: grouped, within screen -------------------------------------
    t0 = time.time()
    fold_a = deal_folds(frame, groups, N_FOLDS)
    out["fold_cvA"] = fold_a
    for m in models:
        out[f"{m}_cvA"] = np.nan
    for f in range(N_FOLDS):
        te = fold_a == f
        preds = run_fold(X[~te], y[~te], X[te], groups[~te].to_numpy(), seed_base=f + 1)
        for m in models:
            out.loc[te, f"{m}_cvA"] = preds[m]
        print(f"  CV-A fold {f}: train {int((~te).sum())} test {int(te.sum())}"
              f"  ({time.time() - t0:.0f}s)", flush=True)
    print(f"CV-A done in {time.time() - t0:.0f}s")

    # ---------------- CV-B: leave one paper out ----------------------------------------
    t0 = time.time()
    for m in models:
        out[f"{m}_cvB"] = np.nan
    for i, dataset in enumerate(sorted(frame["dataset"].unique())):
        te = (frame["dataset"] == dataset).to_numpy()
        preds = run_fold(X[~te], y[~te], X[te], groups[~te].to_numpy(), seed_base=i + 11)
        for m in models:
            out.loc[te, f"{m}_cvB"] = preds[m]
        print(f"  CV-B holding out {dataset}: train {int((~te).sum())} test {int(te.sum())}"
              f"  ({time.time() - t0:.0f}s)", flush=True)
    print(f"CV-B done in {time.time() - t0:.0f}s")

    # ---------------- CV-C: within one context, trained on that context alone -----------
    # One independent 5-fold run per context: the model that scores a Koeppel HEK293T row has
    # seen Koeppel HEK293T rows and nothing else -- no other cell line, no other paper. This is
    # the "I ran this one screen, score the rest of my library" case, and it is the only scheme
    # here in which the training readout, cell line and assay scale all match the test rows.
    t0 = time.time()
    for m in models:
        out[f"{m}_cvC"] = np.nan
    for i, ctx in enumerate(sorted(frame["context_id"].unique())):
        sel = (frame["context_id"] == ctx).to_numpy()
        pos = np.flatnonzero(sel)
        sub = frame[sel].reset_index(drop=True)
        g_sub = groups[sel].reset_index(drop=True)
        X_sub, y_sub = X[sel], y[sel]
        fold_c = deal_folds(sub, g_sub, N_FOLDS)
        for f in range(N_FOLDS):
            te = fold_c == f
            # one network per fold, not a seed ensemble: 8 contexts x 5 folds = 40 models
            preds = run_fold(X_sub[~te], y_sub[~te], X_sub[te], g_sub[~te].to_numpy(),
                             seed_base=100 + i * N_FOLDS + f, n_seeds=1)
            for m in models:
                out.loc[pos[te], f"{m}_cvC"] = preds[m]
        print(f"  CV-C {ctx:<28} {int(sel.sum()):>6} rows, {g_sub.nunique():>5} groups"
              f"  ({time.time() - t0:.0f}s)", flush=True)
    print(f"CV-C done in {time.time() - t0:.0f}s")

    # ---------------- CV-D: CV-C plus the 11 engineered tabular features ---------------
    # Identical to CV-C in every respect -- same folds, same seeds, same one network per fold --
    # except that pegRNA geometry and composition are appended to the one-hot. Kept as a separate
    # column rather than replacing CV-C, so the two are directly comparable.
    t0 = time.time()
    TAB = tabular(frame).astype(np.float32)
    X_tab = np.hstack([X, TAB]).astype(np.float32)
    for m in models:
        out[f"{m}_cvD"] = np.nan
    for i, ctx in enumerate(sorted(frame["context_id"].unique())):
        sel = (frame["context_id"] == ctx).to_numpy()
        pos = np.flatnonzero(sel)
        sub = frame[sel].reset_index(drop=True)
        g_sub = groups[sel].reset_index(drop=True)
        Xd, y_sub = X_tab[sel], y[sel]
        fold_d = deal_folds(sub, g_sub, N_FOLDS)
        for f in range(N_FOLDS):
            te = fold_d == f
            preds = run_fold(Xd[~te], y_sub[~te], Xd[te], g_sub[~te].to_numpy(),
                             seed_base=100 + i * N_FOLDS + f, n_seeds=1, n_tab=TAB.shape[1])
            for m in models:
                out.loc[pos[te], f"{m}_cvD"] = preds[m]
        print(f"  CV-D {ctx:<28} {int(sel.sum()):>6} rows"
              f"  ({time.time() - t0:.0f}s)", flush=True)
    print(f"CV-D done in {time.time() - t0:.0f}s   (+{TAB.shape[1]} tabular features)")

    # convert logit predictions back to a percentage, for calibration comparisons
    for m in models:
        for cv in ("cvA", "cvB", "cvC", "cvD"):
            out[f"{m}_{cv}_pct"] = to_percent(out[f"{m}_{cv}"].to_numpy(float))

    dest = ROOT / args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    print(f"wrote {dest}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
