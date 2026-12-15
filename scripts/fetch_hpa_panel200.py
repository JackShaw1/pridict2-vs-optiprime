#!/usr/bin/env python
"""Fetch HPA cell-line nTPM for a ~200-gene DNA-repair, replication and chromatin panel.

Fetches run in a thread pool; HPA serves one page per gene.
"""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "raw" / "hpa" / "celline_ntpm_200.csv"
CELL_LINES = {"HEK293": "HEK293T", "HeLa": "HeLa", "A-549": "A549",
              "HCT 116": "HCT116", "MDA-MB-231": "MDA-MB-231", "HAP1": "HAP1"}
UA = {"User-Agent": "research-script"}
_lock = threading.Lock()

PANEL = """
MLH1 MLH3 MSH2 MSH3 MSH6 PMS1 PMS2 EXO1 RFC1 RFC2 RFC3 RFC4 RFC5 PCNA LIG1 LIG3 LIG4
POLD1 POLD2 POLD3 POLD4 POLE POLE2 POLB POLH POLK POLI POLQ POLM POLL REV1 REV3L
FEN1 DNA2 TREX1 TREX2 EXO5 APEX1 APEX2 XRCC1 PARP1 PARP2 PARG NEIL1 NEIL2 NEIL3
OGG1 MUTYH NTHL1 SMUG1 UNG TDG MPG MBD4 ALKBH2 ALKBH3 MGMT
ERCC1 ERCC2 ERCC3 ERCC4 ERCC5 ERCC6 ERCC8 XPA XPC DDB1 DDB2 RPA1 RPA2 RPA3 GTF2H1
BRCA1 BRCA2 RAD51 RAD51B RAD51C RAD51D RAD52 RAD54L XRCC2 XRCC3 PALB2 BARD1 ABRAXAS1
MRE11 RAD50 NBN ATM ATR CHEK1 CHEK2 TP53BP1 MDC1 H2AX RNF8 RNF168 USP1 FANCD2 FANCI
FANCA FANCB FANCC FANCE FANCF FANCG FANCL FANCM BRIP1 SLX4 ERCC6L2 BLM WRN RECQL RECQL4 RECQL5
PRKDC XRCC4 XRCC5 XRCC6 NHEJ1 DCLRE1C POLN APLF PNKP TDP1 TDP2
SSB SSBP1 LARP1 LARP4 LARP7 PABPC1 ELAVL1 YBX1 HNRNPA1 HNRNPK SRSF1 DDX5 DDX21 EIF4A3
CDK1 CDK2 CDK4 CDK6 CCNA2 CCNB1 CCND1 CCNE1 CDKN1A CDKN1B CDKN2A RB1 E2F1 MCM2 MCM3 MCM4
MCM5 MCM6 MCM7 CDC45 GINS1 GINS2 ORC1 ORC2 CDT1 CDC6 TIMELESS TIPIN CLSPN
SMC1A SMC3 RAD21 STAG1 STAG2 CTCF HMGB1 HMGB2 H1-2 H2AZ1 H3-3A HAT1 KAT2B EP300 CREBBP
HDAC1 HDAC2 SIRT1 SIRT6 DNMT1 DNMT3A DNMT3B TET1 TET2 UHRF1 SETD2 KMT2A EZH2 SUZ12 EED
CHD1 CHD4 SMARCA4 SMARCB1 ARID1A INO80 SRCAP ANP32E
TP53 MDM2 ATRX DAXX NPM1 XRN1 XRN2 TERT
"""


def get(url, tries=3):
    for a in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read().decode("utf-8", "replace")
        except Exception:
            if a == tries - 1:
                return ""
            time.sleep(1.5 * (a + 1))
    return ""


def one(sym):
    try:
        j = get(f"https://www.proteinatlas.org/api/search_download.php?search={sym}"
                f"&format=json&columns=g,eg&compress=no")
        eg = None
        for rec in json.loads(j or "[]"):
            if str(rec.get("Gene", "")).upper() == sym.upper():
                eg = str(rec.get("Ensembl") or "").split(",")[0].strip() or None
                break
        if not eg:
            return None
        html = get(f"https://www.proteinatlas.org/{eg}-{sym}/cell+line")
        vals = {m.group(1): float(m.group(2))
                for m in re.finditer(r'"label":"([^"]+)"[^}]*?"value":"([0-9.]+)"', html)}
        rec = {"gene": sym, "ensembl": eg}
        for hpa, ours in CELL_LINES.items():
            if hpa not in vals:
                return None            # drop genes missing any cell line, keeps the matrix full
            rec[ours] = vals[hpa]
        return rec
    except Exception:
        return None


def main() -> int:
    genes = sorted(set(PANEL.split()))
    print(f"requesting {len(genes)} genes x {len(CELL_LINES)} cell lines ...", flush=True)
    t0 = time.time()
    done = [0]

    def wrapped(s):
        r = one(s)
        with _lock:
            done[0] += 1
            if done[0] % 25 == 0:
                print(f"   {done[0]}/{len(genes)}  ({time.time()-t0:.0f}s)", flush=True)
        return r

    with ThreadPoolExecutor(max_workers=12) as ex:
        out = [r for r in ex.map(wrapped, genes) if r]
    df = pd.DataFrame(out)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\n{len(df)} genes complete across all 6 cell lines "
          f"({len(genes)-len(df)} dropped for missing values)  [{time.time()-t0:.0f}s]")
    print(f"-> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
