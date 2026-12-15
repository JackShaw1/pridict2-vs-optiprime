#!/usr/bin/env python
"""Fetch Human Protein Atlas cell-line RNA abundance (nTPM) for the mechanistic gene panel.

Values are transcript abundance (nTPM).
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "raw" / "hpa" / "celline_ntpm.csv"

PANEL = [
    # MutS recognition complexes: MutS-alpha (MSH2+MSH6), MutS-beta (MSH2+MSH3)
    "MSH2", "MSH3",
    # MutL complexes: MutL-alpha (MLH1+PMS2), MutL-beta (MLH1+PMS1), MutL-gamma (MLH1+MLH3)
    "MLH1", "PMS1", "PMS2", "MLH3",
    # cell-cycle control; prime-editing outcome is cell-cycle dependent
    "CDK2",
]
# HPA's spelling for each cell line we need
CELL_LINES = {
    "HEK293": "HEK293T", "HeLa": "HeLa", "A-549": "A549",
    "HCT 116": "HCT116", "MDA-MB-231": "MDA-MB-231", "HAP1": "HAP1",
}
UA = {"User-Agent": "research-script"}


def get(url: str, tries: int = 4) -> str:
    for a in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read().decode("utf-8", "replace")
        except Exception:
            if a == tries - 1:
                raise
            time.sleep(2 * (a + 1))
    return ""


def ensembl_id(symbol: str) -> str | None:
    url = (f"https://www.proteinatlas.org/api/search_download.php?search={symbol}"
           f"&format=json&columns=g,eg&compress=no")
    for rec in json.loads(get(url)):
        if str(rec.get("Gene", "")).upper() == symbol.upper():
            eg = rec.get("Ensembl")
            if eg:
                return str(eg).split(",")[0].strip()
    return None


def celline_ntpm(ensg: str, symbol: str) -> dict:
    html = get(f"https://www.proteinatlas.org/{ensg}-{symbol}/cell+line")
    # the bar chart ships as {"pos":N,"label":"<cell line>",...,"value":"<nTPM>"}
    out = {}
    for m in re.finditer(r'"label":"([^"]+)"[^}]*?"value":"([0-9.]+)"', html):
        out[m.group(1)] = float(m.group(2))
    return out


def main() -> int:
    rows = []
    for sym in PANEL:
        eg = ensembl_id(sym)
        if eg is None:
            print(f"  {sym:<7} ENSG lookup FAILED", flush=True)
            continue
        vals = celline_ntpm(eg, sym)
        rec = {"gene": sym, "ensembl": eg}
        miss = []
        for hpa_name, ours in CELL_LINES.items():
            if hpa_name in vals:
                rec[ours] = vals[hpa_name]
            else:
                rec[ours] = float("nan")
                miss.append(hpa_name)
        rows.append(rec)
        print(f"  {sym:<7} {eg}  " + "  ".join(
            f"{c}={rec[c]:.1f}" if rec[c] == rec[c] else f"{c}=NA" for c in CELL_LINES.values())
            + (f"   MISSING {miss}" if miss else ""), flush=True)
        time.sleep(0.3)
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nwrote {OUT.relative_to(ROOT)}  ({len(df)} genes x {len(CELL_LINES)} cell lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
