#!/usr/bin/env python
"""Gene panel and DeepPrime subset shared by loco_abundance.py and gene_ko_simulation.py.

IMPORTANT lists genes with a mechanistic role in prime editing; RANDOM lists genes from outside
the repair pathways, fetched by fetch_hpa_random25.py. Both halves take the first N_DEFAULT
entries, so they are the same width. Only DeepPrime substitution rows are used.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HPA = ROOT / "data" / "raw" / "hpa"

# Genes with a mechanistic role in prime editing, in rank order.
IMPORTANT = [
    # --- mismatch repair
    "MLH1",    # MutL-alpha
    "PMS2",    # MutL-alpha nuclease partner
    "MSH2",    # MutS-alpha
    "MSH6",    # MutS-alpha partner
    "EXO1",    # mismatch-repair excision nuclease
    # --- flap metabolism and pegRNA stability
    "SSB",     # La
    "FEN1",    # 5' flap endonuclease
    "TREX2",   # 3' exonuclease
    # --- sealing and clamp loading
    "LIG1",    # nick ligase
    "PCNA",    # sliding clamp
    # --- second ten
    "MSH3",    # MutS-beta
    "MLH3",    # MutL-gamma
    "PMS1",    # MutL-beta
    "DNA2",    # nuclease/helicase, 5' flap processing
    "RPA1",    # ssDNA binding
    "LIG3",    # alternative nick ligase
    "XRCC1",   # LIG3 scaffold
    "RFC1",    # clamp loader
    "POLD1",   # pol delta catalytic subunit
    "POLD3",   # pol delta subunit
]

# Genes with zero nTPM in every cell line are skipped.
N_RANDOM = 20

# How many of each half the figures use. The two halves are kept equal in width.
N_DEFAULT = 10


def load_panel(n_important: int = N_DEFAULT, n_random: int = N_DEFAULT,
               verbose: bool = True) -> tuple[pd.DataFrame, list, list]:
    """Return (frame of n_important + n_random genes x cell lines, important names, random names).

    Both halves are prefixes of the ordered lists above, so a caller asking for fewer genes gets a
    strict subset of what a caller asking for more gets.
    """
    want = IMPORTANT[:n_important]
    p200 = pd.read_csv(HPA / "celline_ntpm_200.csv")
    rnd = pd.read_csv(HPA / "celline_ntpm_random25.csv")
    cells = [c for c in rnd.columns if c not in ("gene", "ensembl")]

    missing = sorted(set(want) - set(p200.gene))
    if missing:
        raise ValueError(f"mechanistic genes absent from the HPA table: {missing}")
    # reindex rather than isin, so the frame keeps IMPORTANT's rank order rather than the table's
    imp = p200.set_index("gene").loc[want].reset_index()

    live = rnd[rnd[cells].max(axis=1) > 0].reset_index(drop=True)
    dropped = sorted(set(rnd.gene) - set(live.gene))
    rndN = live.head(n_random).reset_index(drop=True)
    if len(rndN) < n_random:
        raise ValueError(f"only {len(rndN)} live random genes, need {n_random}; fetch more with "
                         "fetch_hpa_random25.py")

    panel = pd.concat([imp, rndN], ignore_index=True)
    if verbose:
        print(f"panel: {len(imp)} mechanistic + {len(rndN)} random = {len(panel)} genes")
        print(f"  mechanistic: {' '.join(imp.gene)}")
        print(f"  random     : {' '.join(rndN.gene)}")
        if dropped:
            print(f"  skipped (zero in every cell line): {' '.join(dropped)}")
    return panel, imp.gene.tolist(), rndN.gene.tolist()


def load_deepprime(subs_only: bool = True, verbose: bool = True) -> pd.DataFrame:
    """The DeepPrime training table, substitutions only by default."""
    tr = pd.read_csv(ROOT / "data" / "processed" / "deepprime_train.csv.gz")
    if not subs_only:
        return tr
    out = tr[tr.type_sub == 1].reset_index(drop=True)
    if verbose:
        print(f"DeepPrime substitutions only: {len(out):,} of {len(tr):,} rows, "
              f"{out.cell_line.nunique()} cell lines")
    return out


def derange_training(train_lines, seed: int = 0) -> dict:
    """A fixed-point-free remap of the cell lines: no line keeps its own abundance vector.

    The column values and their collinearity are untouched; only the gene-to-cell-line pairing
    changes.
    """
    names = list(train_lines)
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(len(names))
        if not any(p[i] == i for i in range(len(names))):
            return {names[i]: names[p[i]] for i in range(len(names))}
