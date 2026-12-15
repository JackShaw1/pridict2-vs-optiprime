#!/usr/bin/env python
"""Reduce the merged benchmark to the analysis table committed in this repo.

target_seq holds whatever genomic context each row was built from, which for the Cirincione rows
is an entire gene locus. Nothing downstream reads more than a few hundred bases around the
protospacer, so this keeps a fixed window and re-bases ps to match. Columns are restricted to
those the analysis and figure scripts read.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"

UPSTREAM = 150          # bases kept 5' of the protospacer start
DOWNSTREAM = 250        # bases kept 3' of it

KEEP = [
    # identity and context
    "row_id", "dataset", "site", "context_id", "cell_line", "mmr_status", "editor", "time_days",
    # the edit
    "edit_type", "edit_len", "ref", "alt", "dist_to_nick", "pridict_key",
    # pegRNA design
    "spacer_dna", "pbs_len", "rtt_len", "rt_overhang", "native_rtt_len",
    # sequence frame (target_seq trimmed, ps re-based below)
    "target_seq", "ps",
    # measurement
    "measured", "measured_desc", "n_replicates",
    # predictions
    "pridict2_HEK", "pridict2_K562",
    "optiprime_zeroshot", "optiprime_transfer",
]


def main() -> int:
    src = PROC / "benchmark_scored.csv"
    frame = pd.read_csv(src, keep_default_na=False, na_values=[""], low_memory=False)
    before = src.stat().st_size / 1e6

    seqs, new_ps = [], []
    for _, r in frame.iterrows():
        seq, ps = str(r["target_seq"]).upper(), int(r["ps"])
        start = max(0, ps - UPSTREAM)
        seqs.append(seq[start:ps + DOWNSTREAM])
        new_ps.append(ps - start)
    out = frame[KEEP].copy()
    out["target_seq"] = seqs
    out["ps"] = new_ps

    # every window the downstream scripts slice must lie inside the trimmed sequence
    nick = out["ps"] + 17
    need_lo = (nick - 34).min(), (out["ps"] - out["pbs_len"]).min()
    need_hi = (nick + 34).max(), (nick + out["rtt_len"]).max(), (out["ps"] + 20).max()
    assert min(need_lo) >= 0, f"trimmed too far upstream: {need_lo}"
    assert max(need_hi) <= out["target_seq"].str.len().min(), (
        f"trimmed too far downstream: need {max(need_hi)}, "
        f"shortest window {out['target_seq'].str.len().min()}")

    dest = PROC / "benchmark.csv.gz"
    out.to_csv(dest, index=False, compression="gzip")
    after = dest.stat().st_size / 1e6
    print(f"{src.name}  {before:7.1f} MB  {frame.shape[1]} cols")
    print(f"{dest.name}  {after:7.1f} MB  {out.shape[1]} cols   ({before / after:.0f}x smaller)")
    print(f"target_seq now {out.target_seq.str.len().min()}-{out.target_seq.str.len().max()} bp, "
          f"ps re-based to {sorted(out.ps.unique())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
