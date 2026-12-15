#!/usr/bin/env python
"""Join the PRIDICT2.0 and OptiPrime predictions onto the harmonised benchmark rows."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=PROC / "benchmark_rows.csv")
    parser.add_argument("--pridict", type=Path, default=ROOT / "results" / "pridict_scores.csv")
    parser.add_argument("--zeroshot", type=Path, default=ROOT / "results" / "optiprime_zeroshot.csv")
    parser.add_argument("--transfer", type=Path, default=ROOT / "results" / "optiprime_transfer.csv")
    parser.add_argument("--uniform", type=Path, default=ROOT / "results" / "optiprime_uniform.csv")
    parser.add_argument("--out", type=Path, default=PROC / "benchmark_scored.csv")
    args = parser.parse_args()

    rows = pd.read_csv(args.rows, keep_default_na=False, na_values=[""])
    if args.pridict.is_file():
        pr = pd.read_csv(args.pridict)
        keys = ["pridict_key", "pbs_len", "rt_overhang"]
        pr = pr.drop_duplicates(keys)[keys + ["pridict2_HEK", "pridict2_K562",
                                              "pridict2_n_designs", "pridict2_match"]]
        rows = rows.merge(pr, on=keys, how="left")
        print(f"  pridict2: {rows['pridict2_HEK'].notna().sum()} / {len(rows)} rows scored")
    else:
        print(f"  (skipping pridict2: {args.pridict} not found)")

    for name, path in (("zeroshot", args.zeroshot), ("transfer", args.transfer),
                       ("uniform", args.uniform)):
        if not path.is_file():
            print(f"  (skipping {name}: {path} not found)")
            continue
        pred = pd.read_csv(path)[["row_id", "optiprime_edited"]]
        # OptiPrime returns a predicted edited fraction; the measurements are percentages
        pred[f"optiprime_{name}"] = 100.0 * pred["optiprime_edited"]
        rows = rows.merge(pred[["row_id", f"optiprime_{name}"]], on="row_id", how="left")
        print(f"  {name}: {rows[f'optiprime_{name}'].notna().sum()} / {len(rows)} rows scored")

    rows.to_csv(args.out, index=False)
    print(f"\n{len(rows)} rows -> {args.out}")
    cols = [c for c in ("pridict2_HEK", "pridict2_K562", "optiprime_zeroshot",
                        "optiprime_transfer", "optiprime_uniform") if c in rows.columns]
    both = rows.dropna(subset=cols)
    print(f"{len(both)} rows have every predictor scored")
    print(both.groupby(["dataset", "context_id"]).size().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
