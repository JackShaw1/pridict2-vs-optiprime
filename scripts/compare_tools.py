#!/usr/bin/env python
"""Head-to-head comparison of OptiPrime and PRIDICT2.0 per cell context, at two tiers.

    Tier A  neither tool tuned. OptiPrime is given a group name outside its twelve trained
            lab x cell-type groups; PRIDICT2.0 reports its default HEK293T head.
    Tier B  each tool given its closest match. OptiPrime is given the nearest trained group with
            the same MMR status; PRIDICT2.0 is given whichever of its two heads matches.

Writes results/head_to_head.csv. Figure 1 is drawn from the tier B rows.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
N_BOOT = 4000
CONTEXT_ORDER = [
    "Koeppel HEK293T", "Koeppel HAP1", "Koeppel HAP1dMLH1",
    "Herger HAP1 PEmax", "Herger HAP1 PEmax+MLH1dn", "Herger HAP1 SMARCB1 +MLH1dn",
    "Cirincione K562 PEmax", "Cirincione K562 PEmaxKO",
]
TIERS = [("A", "optiprime_zeroshot", "pridict2_HEK"),
         ("B", "optiprime_transfer", "pridict2_matched")]


def rho(x, y):
    return float(stats.spearmanr(x, y).statistic)


def paired_bootstrap(meas, a, b, seed=0):
    """Resample rows; return the CI on rho(a) - rho(b) and a two-sided bootstrap p."""
    rng = np.random.default_rng(seed)
    n = len(meas)
    d = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, n)
        d[i] = rho(a[idx], meas[idx]) - rho(b[idx], meas[idx])
    d = d[np.isfinite(d)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2.0 * min((d <= 0).mean(), (d >= 0).mean())
    return lo, hi, min(1.0, max(p, 1.0 / d.size))


def main() -> int:
    frame = pd.read_csv(ROOT / "data" / "processed" / "benchmark.csv.gz",
                        keep_default_na=False, na_values=[""])
    deficient = frame["mmr_status"].str.contains("deficient")
    frame["pridict2_matched"] = np.where(deficient, frame["pridict2_HEK"], frame["pridict2_K562"])

    rows = []
    for tier, a_col, b_col in TIERS:
        for ctx in CONTEXT_ORDER:
            block = frame[frame["context_id"] == ctx]
            meas = block["measured"].to_numpy(float)
            a, b = block[a_col].to_numpy(float), block[b_col].to_numpy(float)
            ok = np.isfinite(meas) & np.isfinite(a) & np.isfinite(b)
            meas, a, b = meas[ok], a[ok], b[ok]
            ra, rb = rho(a, meas), rho(b, meas)
            lo, hi, p = paired_bootstrap(meas, a, b)
            winner = "OptiPrime" if lo > 0 else ("PRIDICT2" if hi < 0 else "tie")
            rows.append(dict(tier=tier, context=ctx, n=int(ok.sum()),
                             rho_optiprime=ra, rho_pridict2=rb,
                             delta=ra - rb, d_lo=lo, d_hi=hi, p=p, winner=winner))

    table = pd.DataFrame(rows)
    dest = ROOT / "results" / "head_to_head.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(dest, index=False)

    for tier, a_col, b_col in TIERS:
        t = table[table.tier == tier]
        print(f"\nTIER {tier}:  {a_col}  vs  {b_col}")
        print(f"{'context':<26}{'n':>5}{'OptiPrime':>11}{'PRIDICT2':>11}"
              f"{'delta [95% CI]':>26}{'p':>8}   winner")
        for _, r in t.iterrows():
            print(f"{r.context:<26}{int(r.n):>5}{r.rho_optiprime:>+11.3f}{r.rho_pridict2:>+11.3f}"
                  f"{f'{r.delta:+.3f} [{r.d_lo:+.2f},{r.d_hi:+.2f}]':>26}{r.p:>8.3f}   {r.winner}")
        n = len(t)
        print(f"  OptiPrime better in {(t.winner == 'OptiPrime').sum()}/{n}, "
              f"PRIDICT2.0 in {(t.winner == 'PRIDICT2').sum()}/{n}, "
              f"{(t.winner == 'tie').sum()}/{n} indistinguishable")
    print(f"\nwrote {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
