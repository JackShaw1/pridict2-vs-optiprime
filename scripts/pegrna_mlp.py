#!/usr/bin/env python
"""The pegRNA encoding and MLP shared by every experiment in this repository.

Encoding
--------
Each pegRNA component is one-hot encoded per nucleotide and the blocks are concatenated into a
single input vector:

    [ spacer (20) | primer binding site (<= PBS_MAX) | RT template (<= RTT_MAX) ] x 4 bases

The spacer is the library's protospacer as cloned. The PBS and RT template are taken on the
pegRNA strand -- the reverse complement of the target -- the PBS over the ``pbs_len`` nucleotides
5' of the nick on the unedited target, and the RT template over the ``rtt_len`` nucleotides 3' of
the nick on the edited target, so an inserted or substituted base is part of the encoding.

Components shorter than their block are zero-padded on the 3' side. Block widths are passed
explicitly between fit and apply, so both share a layout.

features() returns the 11 engineered design columns in TAB_NAMES order, unscaled; callers append
and standardise them.

Target
------
Editing efficiency is modelled on the logit scale: percentages are converted to fractions, clipped
to [1e-3, 1 - 1e-3], and mapped through log(p / (1 - p)).
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

BASES = "ACGT"
NICK_IN_PROTO = 17          # the nick sits after protospacer position 17
SPACER_LEN = 20
_COMPLEMENT = str.maketrans("ACGT", "TGCA")


# ---------------------------------------------------------------------------------------
# sequence reconstruction
# ---------------------------------------------------------------------------------------
def revcomp(seq: str) -> str:
    return seq.translate(_COMPLEMENT)[::-1]


def _clean(value) -> str:
    """Normalise a ref/alt cell to a bare uppercase sequence ('' for absent)."""
    s = str(value).upper().strip()
    return "" if s in ("", "NAN", "NONE", "-") else s


def edited_strand(row) -> str:
    """The target strand carrying the edit.

    Uses a pre-computed ``target_edited`` column when the table has one (DeepPrime ships it);
    otherwise reconstructs it from ref/alt and the edit's offset from the nick, which is how
    build_benchmark.py defined ``dist_to_nick`` (= edit_pos - nick).
    """
    pre = _clean(row["target_edited"]) if "target_edited" in row.index else ""
    if pre:
        return pre
    target = str(row["target_seq"]).upper()
    nick = int(row["ps"]) + NICK_IN_PROTO
    edit_pos = nick + int(row["dist_to_nick"])
    ref, alt = _clean(row.get("ref", "")), _clean(row.get("alt", ""))
    return target[:edit_pos] + alt + target[edit_pos + len(ref):]


def components(row) -> Tuple[str, str, str]:
    """(spacer, pbs, rtt) as the pegRNA carries them, 5'->3'."""
    target = str(row["target_seq"]).upper()
    ps = int(row["ps"])
    nick = ps + NICK_IN_PROTO
    pbs_len, rtt_len = int(row["pbs_len"]), int(row["rtt_len"])

    spacer = _clean(row.get("spacer_dna", "")) or target[ps:ps + SPACER_LEN]
    pbs = revcomp(target[max(nick - pbs_len, 0):nick])
    rtt = revcomp(edited_strand(row)[nick:nick + rtt_len])
    return spacer, pbs, rtt


# ---------------------------------------------------------------------------------------
# one-hot encoding
# ---------------------------------------------------------------------------------------
def _one_hot(seq: str, width: int) -> np.ndarray:
    out = np.zeros((width, 4), dtype=np.float32)
    for i, ch in enumerate(seq[:width]):
        j = BASES.find(ch)
        if j >= 0:
            out[i, j] = 1.0
    return out.reshape(-1)


def block_widths(df: pd.DataFrame) -> Tuple[int, int, int]:
    """Padded width of each component block, from the longest example in this table."""
    return SPACER_LEN, int(df["pbs_len"].max()), int(df["rtt_len"].max())


def encode(df: pd.DataFrame, widths: Sequence[int] | None = None) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """One-hot encode spacer, PBS and RT template; return (X, widths).

    Pass ``widths`` from the training table when encoding a test table, so both share a layout.
    """
    w = tuple(widths) if widths is not None else block_widths(df)
    spacer_w, pbs_w, rtt_w = w
    rows = []
    for _, r in df.iterrows():
        spacer, pbs, rtt = components(r)
        rows.append(np.concatenate([
            _one_hot(spacer, spacer_w),
            _one_hot(pbs, pbs_w),
            _one_hot(rtt, rtt_w),
        ]))
    return np.vstack(rows).astype(np.float32), w


# One input layout for both tables the cell-type experiments touch: the DeepPrime training table
# reaches PBS 17, the benchmark reaches RT template 58. Fixed rather than measured per table,
# because those models train on DeepPrime and are applied to Herger, and the two must agree column
# for column.
WIDTHS = (SPACER_LEN, 17, 58)

# The three Herger HAP1 contexts: the held-out cell line for the abundance experiments.
HERGER = ["Herger HAP1 PEmax", "Herger HAP1 PEmax+MLH1dn", "Herger HAP1 SMARCB1 +MLH1dn"]


def features(df: pd.DataFrame) -> np.ndarray:
    """The shared one-hot encoding on the fixed transfer layout (380 inputs)."""
    too_long = df[(df["pbs_len"] > WIDTHS[1]) | (df["rtt_len"] > WIDTHS[2])]
    if len(too_long):
        raise ValueError(
            f"{len(too_long)} row(s) exceed the fixed block widths {WIDTHS}; widen WIDTHS rather "
            "than letting components be truncated silently."
        )
    return encode(df, widths=WIDTHS)[0]


def feature_names(widths: Sequence[int]) -> list:
    spacer_w, pbs_w, rtt_w = widths
    names = []
    for block, width in (("spacer", spacer_w), ("pbs", pbs_w), ("rtt", rtt_w)):
        names += [f"{block}_{i + 1}_{b}" for i in range(width) for b in BASES]
    return names


def logit(pct) -> np.ndarray:
    """Editing efficiency in percent -> logit of the fraction."""
    p = np.clip(np.asarray(pct, dtype=float) / 100.0, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p)).astype(np.float32)


def to_percent(z) -> np.ndarray:
    """Inverse of `logit`, for calibration comparisons."""
    return 100.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


# ---------------------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------------------
class MLP(nn.Module):
    """Fully connected, two hidden layers, ReLU, dropout."""

    def __init__(self, n_in: int, hidden: int = 64, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit(model: nn.Module, x_tr, y_tr, x_va, y_va, seed: int, epochs: int = 400,
        patience: int = 40, batch: int = 64, lr: float = 1e-3, wd: float = 1e-4) -> nn.Module:
    """Adam on mean squared error, early stopping on the validation split."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.MSELoss()
    if len(x_tr) == 0 or len(x_va) == 0:
        raise ValueError(
            f"empty split: {len(x_tr)} training and {len(x_va)} validation rows. With k folds the "
            "caller must leave a non-empty remainder after removing both the test fold and the "
            "validation fold, so k >= 3."
        )
    xt, yt, xv, yv = (torch.from_numpy(np.ascontiguousarray(a))
                      for a in (x_tr, y_tr, x_va, y_va))
    n = len(xt)
    size = min(batch, n)
    best, best_state, bad = np.inf, None, 0
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, size):
            idx = perm[i:i + size]
            opt.zero_grad()
            loss_fn(model(xt[idx]), yt[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            va = float(loss_fn(model(xv), yv))
        if va < best - 1e-5:
            best, bad = va, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def pred(model: nn.Module, x) -> np.ndarray:
    with torch.no_grad():
        return model(torch.from_numpy(np.ascontiguousarray(x))).numpy()


# ---------------------------------------------------------------------------------------
# optional tabular block -- pegRNA geometry and composition, appended to the one-hot
# ---------------------------------------------------------------------------------------
# The pegRNA-design features the first version of this model used, trimmed twice.  Dropped are
# the 8 cell-context columns (mmr_deficient, log_days, cell_* and editor_*), because figure 1 now
# trains one model per context, within which every one of them is constant; and the 20 base-identity
# columns (alt/ref first and last base, alt base fractions, edit-type flags), because the edit and
# its flanks are already in the one-hot block position by position.  What remains is the 12
# summaries the one-hot cannot express: lengths, offsets, GC fraction and melting temperature.
# One more was then removed as redundant -- see the note on native_rtt_len below.
def gc(seq: str) -> float:
    return (seq.count("G") + seq.count("C")) / len(seq) if seq else 0.0


def tm(seq: str) -> float:
    """GC-based melting temperature proxy (Wallace for short, Marmur for longer)."""
    if not seq:
        return 0.0
    g, c = seq.count("G"), seq.count("C")
    a, t = seq.count("A"), seq.count("T")
    if len(seq) <= 13:
        return 2.0 * (a + t) + 4.0 * (g + c)
    return 64.9 + 41.0 * (g + c - 16.4) / len(seq)


# native_rtt_len is deliberately absent.  Koeppel's library uses a 34 nt 3' homology arm, but
# PRIDICT2.0 accepts only 3-19, so every model here is scored on a substitute design trimmed to
# 19 -- making native_rtt_len exactly rtt_len + 15 for Koeppel and rtt_len elsewhere.  Within a
# single context that is an affine function of a column already present, and it describes 15 bases
# the network is never shown, since components() builds the RT template from rtt_len.
TAB_NAMES = ["edit_len", "log_edit_len", "dist_to_nick",
             "pbs_len", "rtt_len", "rt_overhang",
             "pbs_gc", "pbs_tm", "rtt_gc", "spacer_gc", "spacer_tm"]


def tabular(df: pd.DataFrame) -> np.ndarray:
    """The 11 engineered columns, in TAB_NAMES order. Unscaled -- the caller standardises."""
    rows = []
    for _, r in df.iterrows():
        spacer, pbs, rtt = components(r)
        elen = float(r["edit_len"])
        rows.append([
            elen, float(np.log1p(elen)), float(r["dist_to_nick"]),
            float(r["pbs_len"]), float(r["rtt_len"]), float(r["rt_overhang"]),
            gc(pbs), tm(pbs), gc(rtt), gc(spacer), tm(spacer),
        ])
    return np.asarray(rows, dtype=np.float32)
