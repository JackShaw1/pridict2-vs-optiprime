#!/usr/bin/env python
"""Per-context rank accuracy for both published tools and the MLP. Writes the table figure 1 reads.

Spearman rho is computed within each cell context and never pooled across them. Koeppel's three
contexts are scored separately at each locus and averaged unweighted; the Herger and Cirincione
contexts are pooled. The rho_mode column records which applies and n_loci_scored how many loci
entered a locus-averaged value.

Each context is scored on the rows where every model has a prediction.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
CONTEXT_ORDER = [
    "Koeppel HEK293T", "Koeppel HAP1", "Koeppel HAP1dMLH1",
    "Herger HAP1 PEmax", "Herger HAP1 PEmax+MLH1dn", "Herger HAP1 SMARCB1 +MLH1dn",
    "Cirincione K562 PEmax", "Cirincione K562 PEmaxKO",
]
# contexts whose rho is averaged over loci rather than pooled, and the column naming the locus
LOCUS_AVERAGED = {"Koeppel HEK293T", "Koeppel HAP1", "Koeppel HAP1dMLH1"}
LOCUS_COL = "site"
MIN_PER_LOCUS = 25   # a locus with fewer scored pegRNAs than this does not enter the average
MODELS = [
    ("pridict2_matched", "PRIDICT2.0, MMR-matched head"),
    ("optiprime_transfer", "OptiPrime, nearest trained group"),
    ("nn_cvC", "MLP, this context alone, sequence only"),
    ("nn_cvD", "MLP, this context alone, + 11 design features"),
    ("nn_cvA", "MLP, all three papers pooled, locus held out"),
    ("nn_cvB", "MLP, whole paper held out"),
]


def rho(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return float("nan")
    return float(stats.spearmanr(x[m], y[m]).statistic)


def rho_by_locus(pred, meas, locus):
    """Mean of the per-locus Spearman rho, each locus weighted equally.

    Returns the mean and the loci that entered it. A locus is skipped when it carries fewer than
    MIN_PER_LOCUS scored pegRNAs or when rho is undefined there (a constant prediction).
    """
    per = {}
    for name in pd.unique(locus):
        sel = locus == name
        if sel.sum() < MIN_PER_LOCUS:
            continue
        r = rho(pred[sel], meas[sel])
        if np.isfinite(r):
            per[name] = r
    if not per:
        return float("nan"), per
    return float(np.mean(list(per.values()))), per


def main() -> int:
    bench = pd.read_csv(ROOT / "data" / "processed" / "benchmark.csv.gz",
                        keep_default_na=False, na_values=[""])
    oof = pd.read_csv(ROOT / "results" / "nn_oof_predictions.csv")
    frame = bench.merge(oof[["row_id"] + [c for c in oof.columns if c.startswith(("nn_", "fold"))]],
                        on="row_id", how="left", validate="one_to_one")

    # PRIDICT2.0 ships two heads and no MMR input, so the head choice is its only MMR lever:
    # HEK293T is functionally MMR-impaired, K562 MMR-proficient.
    deficient = frame["mmr_status"].str.contains("deficient")
    frame["pridict2_matched"] = np.where(deficient, frame["pridict2_HEK"], frame["pridict2_K562"])

    rows = []
    per_locus_rows = []
    for ctx in CONTEXT_ORDER:
        block = frame[frame["context_id"] == ctx]
        meas = block["measured"].to_numpy(float)
        ok = np.isfinite(meas)
        for col, _ in MODELS:
            ok &= np.isfinite(block[col].to_numpy(float))
        m = meas[ok]
        by_locus = ctx in LOCUS_AVERAGED
        locus = block[LOCUS_COL].to_numpy()[ok]
        rec = {
            "context": ctx,
            "n": int(ok.sum()),
            # how many distinct protospacers the context spans
            "n_spacers": int(np.unique(block["spacer_dna"].to_numpy()[ok]).size),
            "median_measured": float(np.median(m)),
            "rho_mode": "locus-averaged" if by_locus else "pooled",
        }
        for col, _ in MODELS:
            pred = block[col].to_numpy(float)[ok]
            if by_locus:
                rec[f"rho_{col}"], per = rho_by_locus(pred, m, locus)
                rec["n_loci_scored"] = len(per)
                for name, r in per.items():
                    per_locus_rows.append(dict(context=ctx, locus=name, model=col,
                                               n=int((locus == name).sum()), rho=r))
            else:
                rec[f"rho_{col}"] = rho(pred, m)
                rec["n_loci_scored"] = pd.NA
        rows.append(rec)

    table = pd.DataFrame(rows)
    dest = ROOT / "results" / "per_context_rho.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(dest, index=False)

    # the values behind every locus-averaged cell above, so the average can be audited
    detail = pd.DataFrame(per_locus_rows)
    detail_dest = ROOT / "results" / "per_locus_rho.csv"
    detail.to_csv(detail_dest, index=False)

    hdr = f"{'context':<26}{'n':>5}{'spacers':>9}{'med %':>8}"
    for col, _ in MODELS:
        hdr += f"{col.replace('_matched', '').replace('_transfer', ''):>14}"
    print(hdr)
    for _, r in table.iterrows():
        mark = "*" if r["rho_mode"] == "locus-averaged" else " "
        line = (f"{r['context']:<25}{mark}{int(r['n']):>5}{int(r['n_spacers']):>9}"
                f"{r['median_measured']:>8.2f}")
        for col, _ in MODELS:
            line += f"{r[f'rho_{col}']:>+14.3f}"
        print(line)
    print("  * rho computed at each locus and averaged; the rest are pooled over the context")
    print(f"\nmean rho across the {len(table)} contexts:")
    for col, label in MODELS:
        print(f"  {label:<46}{table[f'rho_{col}'].mean():+.3f}")

    if not detail.empty:
        print("\nper-locus rho behind the averaged contexts:")
        wide = detail.pivot_table(index=["context", "locus", "n"], columns="model", values="rho")
        wide = wide[[c for c, _ in MODELS]]
        print(wide.round(3).to_string())
    print(f"\nwrote {dest.relative_to(ROOT)}")
    print(f"wrote {detail_dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
