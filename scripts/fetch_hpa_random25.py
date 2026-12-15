#!/usr/bin/env python
"""Fetch HPA cell-line nTPM for 25 genes drawn at random from outside the repair panel.

The draw universe is the Ensembl symbol cache the benchmark builds, minus every gene in the
216-gene DNA-repair / replication / chromatin panel. Drawn with a fixed seed; candidates are
drawn in excess and the first 25 with a complete row across every cell line are kept, because
HPA does not report every gene in every line.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_hpa import CELL_LINES, celline_ntpm, ensembl_id

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "raw" / "hpa" / "celline_ntpm_random25.csv"
SEED, WANT, CANDIDATES = 20261214, 25, 45


def universe() -> list:
    cache = json.loads((ROOT / "data" / "processed" / "ensembl_cache.json").read_text())
    panel = set(pd.read_csv(ROOT / "data" / "raw" / "hpa" / "celline_ntpm_200.csv").gene)
    syms = {k for k, v in cache.items()
            if isinstance(v, dict) and str(v.get("id", "")).startswith("ENSG")}
    return sorted(syms - panel)


def main() -> int:
    pool = universe()
    rng = np.random.default_rng(SEED)
    draw = list(rng.choice(pool, size=min(CANDIDATES, len(pool)), replace=False))
    print(f"universe {len(pool)} genes; trying up to {len(draw)} to fill {WANT}\n")

    rows = []
    for sym in draw:
        if len(rows) >= WANT:
            break
        try:
            eg = ensembl_id(sym)
            if eg is None:
                print(f"  {sym:<10} ENSG lookup failed, skipped", flush=True)
                continue
            vals = celline_ntpm(eg, sym)
        except Exception as exc:                       # noqa: BLE001 - report and move on
            print(f"  {sym:<10} fetch failed ({type(exc).__name__}), skipped", flush=True)
            continue
        rec = {"gene": sym, "ensembl": eg}
        miss = [h for h in CELL_LINES if h not in vals]
        if miss:
            print(f"  {sym:<10} missing {miss}, skipped", flush=True)
            continue
        for hpa_name, ours in CELL_LINES.items():
            rec[ours] = vals[hpa_name]
        rows.append(rec)
        print(f"  {sym:<10} {eg}  " + "  ".join(f"{c}={rec[c]:.1f}" for c in CELL_LINES.values()),
              flush=True)
        time.sleep(0.3)

    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nwrote {OUT.relative_to(ROOT)}  ({len(df)} genes x {len(CELL_LINES)} cell lines)")
    if len(df) < WANT:
        print(f"WARNING: only {len(df)} of {WANT} genes resolved; raise CANDIDATES and re-run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
