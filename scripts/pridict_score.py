#!/usr/bin/env python
"""Score caller-supplied pegRNAs with PRIDICT2.0, without enumerating its design space.

PRIDICT2.0's batch mode enumerates every PBS length 7-15 against every RT overhang 3-19 for each
edit and scores all 153. ``pegRNAfinder()`` takes ``PBSlength_variants`` and
``RTseqoverhang_variants`` as arguments, so handing it the single measured design runs PRIDICT2.0's
own featurizer and model over exactly that design.

Input CSV needs: pridict_key, editseq, spacer_dna, pbs_len, rt_overhang.
Output CSV adds: pridict2_HEK, pridict2_K562, pridict2_n_designs, pridict2_match.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent


class _Queue:
    """pegRNAfinder reports status through a multiprocessing queue; we call it inline."""

    def __init__(self):
        self.last = None

    def put(self, item):
        self.last = item


def score_shard(frame: pd.DataFrame, repo: Path, folds: int, quiet: bool) -> pd.DataFrame:
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    import pridict2_pegRNA_design as pd2

    models = pd2.load_pridict_model(run_ids=list(range(folds)))
    tmp = tempfile.mkdtemp(prefix="pridict_")
    queue = _Queue()
    out, t0 = [], time.time()

    # one call per unique edit, asking only for the PBS/overhang lengths that were measured
    for n, (editseq, grp) in enumerate(frame.groupby("editseq", sort=False)):
        pbs = sorted({int(x) for x in grp["pbs_len"]})
        ovh = sorted({int(x) for x in grp["rt_overhang"]})
        name = f"e{n}"
        designs = None
        try:
            pd2.pegRNAfinder(pd.Series({"editseq": editseq, "sequence_name": name}),
                             models, queue, 0, tmp, False, False,
                             PBSlength_variants=pbs, RTseqoverhang_variants=ovh)
            path = Path(tmp) / f"{name}_pegRNA_Pridict_full.csv"
            if path.is_file():
                designs = pd.read_csv(path)
                path.unlink()
        except Exception:
            designs = None

        for _, r in grp.iterrows():
            rec = {"pridict_key": r["pridict_key"], "pbs_len": r["pbs_len"],
                   "rt_overhang": r["rt_overhang"], "spacer_dna": r["spacer_dna"],
                   "pridict2_HEK": np.nan, "pridict2_K562": np.nan,
                   "pridict2_n_designs": 0 if designs is None else len(designs),
                   "pridict2_match": "no_pridict_output"}
            if designs is not None and len(designs):
                d = designs[(designs["PBSlength"] == int(r["pbs_len"]))
                            & (designs["RToverhanglength"] == int(r["rt_overhang"]))]
                if len(d):
                    # libraries swap the 5' base to G for U6, so match on the 3' 19 nt
                    probe = str(r["spacer_dna"]).upper()[-19:]
                    hit = d[d["Spacer-Sequence"].astype(str).str.upper().str[-19:] == probe]
                    if len(hit):
                        rec.update(pridict2_HEK=float(hit["PRIDICT2_0_editing_Score_deep_HEK"].iloc[0]),
                                   pridict2_K562=float(hit["PRIDICT2_0_editing_Score_deep_K562"].iloc[0]),
                                   pridict2_match="matched")
                    else:
                        rec["pridict2_match"] = "spacer_not_designed"
                else:
                    rec["pridict2_match"] = "design_not_enumerated"
            out.append(rec)

        if not quiet and (n + 1) % 200 == 0:
            el = time.time() - t0
            print(f"    {n + 1} edits  {el:.0f}s  {el / (n + 1):.3f} s/edit", flush=True)
    return pd.DataFrame(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pridict-repo", type=Path, required=True)
    ap.add_argument("--folds", type=int, default=5,
                    help="5 = the full ensemble (matches OptiPrime's 5 replicates); 1 = fold-1")
    ap.add_argument("--processes", type=int, default=1)
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    frame = pd.read_csv(args.input, keep_default_na=False, na_values=[""])

    # driver: split the unique edits across worker processes and re-launch self
    if args.shard is None and args.processes > 1:
        work = args.out.parent / f"{args.out.stem}_shards"
        work.mkdir(parents=True, exist_ok=True)
        procs = []
        for i in range(args.processes):
            cmd = [sys.executable, str(Path(__file__).resolve()),
                   "--input", str(args.input.resolve()),
                   "--out", str((work / f"shard_{i:02d}.csv").resolve()),
                   "--pridict-repo", str(args.pridict_repo.resolve()),
                   "--folds", str(args.folds), "--shard", str(i),
                   "--nshards", str(args.processes), "--quiet"]
            procs.append(subprocess.Popen(cmd))
        t0 = time.time()
        codes = [p.wait() for p in procs]
        parts = [pd.read_csv(work / f"shard_{i:02d}.csv")
                 for i in range(args.processes) if (work / f"shard_{i:02d}.csv").is_file()]
        if any(codes) or len(parts) != args.processes:
            print(f"WARNING: {sum(1 for c in codes if c)} shard(s) failed", file=sys.stderr)
        res = pd.concat(parts, ignore_index=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        res.to_csv(args.out, index=False)
        print(f"{len(res)} pegRNAs scored in {time.time() - t0:.0f}s "
              f"({args.processes} processes, {args.folds}-fold)")
        print(res["pridict2_match"].value_counts().to_string())
        return 0

    # worker (or single-process run): take this shard's slice of the unique edits
    edits = frame["editseq"].drop_duplicates().tolist()
    if args.shard is not None:
        mine = set(edits[args.shard::args.nshards])
        frame = frame[frame["editseq"].isin(mine)]
    res = score_shard(frame, args.pridict_repo.resolve(), args.folds, args.quiet)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    if args.shard is None:
        print(f"{len(res)} pegRNAs scored")
        print(res["pridict2_match"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
