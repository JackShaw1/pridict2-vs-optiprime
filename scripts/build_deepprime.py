#!/usr/bin/env python
"""Harmonise DeepPrime Table S2 into the cell-type training table.

Keeps the Library-Small pegRNA set measured across cell lines, restricted to lines with Human
Protein Atlas coverage. HAP1 does not appear here. RHA_len maps to rt_overhang and Edit_pos to
dist_to_nick + 1; the target is 74 bp with the protospacer starting at index 4.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "raw" / "deepprime" / "TableS2_prime_editing_efficiencies.xlsx"
OUT = ROOT / "data" / "processed" / "deepprime_train.csv.gz"

# sheet -> (cell line, editor). Excluded: Library-ClinVar (different library), NRCH-PE2 sheets
# (non-NGG PAM), DLD1 and NIH3T3 (no HPA cell-line entry), and all Library-Off sheets.
SHEETS = {
    "2":  ("HEK293T", "PE2"),          "3":  ("HEK293T", "PE2max"),
    "4":  ("HEK293T", "PE4max"),       "7":  ("HEK293T", "PE2max-epegRNA"),
    "8":  ("HEK293T", "PE4max-epegRNA"),
    "9":  ("HCT116", "PE2"),
    "13": ("MDA-MB-231", "PE2"),
    "14": ("A549", "PE2max"),          "15": ("A549", "PE4max"),
    "16": ("A549", "PE2max-epegRNA"),  "17": ("A549", "PE4max-epegRNA"),
    "18": ("HeLa", "PE2max"),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-dataset", type=int, default=2000,
                    help="cap rows per dataset (0 = all); keeps training inside a few minutes")
    args = ap.parse_args()

    rows = []
    for sheet, (cell, editor) in SHEETS.items():
        d = pd.read_excel(SRC, sheet_name=sheet, header=3)
        d.columns = [str(c).split("\n")[0].strip() for c in d.columns]
        wide = d["Wide target sequence"].astype(str).str.upper()
        keep = wide.str.len().eq(74) & d["Measured_PE_efficiency"].notna()
        d = d[keep]
        if args.per_dataset and len(d) > args.per_dataset:
            d = d.sample(args.per_dataset, random_state=0)
        rows.append(pd.DataFrame({
            "target_seq": d["Wide target sequence"].astype(str).str.upper(),
            # the same window carrying the edit; the RT-template block of the one-hot encoding is
            # read off this strand, so the edited bases are part of the model's input
            "target_edited": d["Edited target sequence"].astype(str).str.upper(),
            "ps": 4,                                   # protospacer starts at index 4 of the 74mer
            "cell_line": cell, "editor": editor,
            "pbs_len": pd.to_numeric(d["PBSlen"], errors="coerce"),
            "rtt_len": pd.to_numeric(d["RTlen"], errors="coerce"),
            "rt_overhang": pd.to_numeric(d["RHA_len"], errors="coerce"),
            "dist_to_nick": pd.to_numeric(d["Edit_pos"], errors="coerce") - 1,
            "edit_len": pd.to_numeric(d["Edit_len"], errors="coerce"),
            "type_sub": pd.to_numeric(d["type_sub"], errors="coerce"),
            "type_ins": pd.to_numeric(d["type_ins"], errors="coerce"),
            "type_del": pd.to_numeric(d["type_del"], errors="coerce"),
            "measured": pd.to_numeric(d["Measured_PE_efficiency"], errors="coerce"),
        }))
        print(f"  sheet {sheet:>2}  {cell:<11} {editor:<17} {len(rows[-1]):>5} rows", flush=True)

    f = pd.concat(rows, ignore_index=True).dropna(subset=["measured", "pbs_len", "rtt_len"])
    # the same pegRNA appears across cell lines; group on it so folds never split it
    f["group"] = f["target_seq"].str[:74] + "_" + f["pbs_len"].astype(int).astype(str) + \
                 "_" + f["rtt_len"].astype(int).astype(str)
    f["edit_type"] = np.where(f.type_ins > 0, "insertion",
                       np.where(f.type_del > 0, "deletion", "SNV"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    f.to_csv(OUT, index=False)
    print(f"\n{len(f)} rows, {f.group.nunique()} unique pegRNA designs, "
          f"{f.cell_line.nunique()} cell lines -> {OUT.relative_to(ROOT)}")
    print(f.groupby(['cell_line','editor']).size().to_string())
    print("\nmeasured efficiency (%):", f.measured.describe()[['min','50%','max']].round(2).to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
