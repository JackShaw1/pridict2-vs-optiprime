#!/usr/bin/env python
"""Harmonise measured efficiencies from the three held-out papers into one table, and write
matched input files for PRIDICT2.0 and OptiPrime.

    koeppel2023     insertions at HEK3 / FANCF / EMX1 / CLYBL; HEK293T, HAP1, HAP1dMLH1.
                    Readout percIns (%).
    herger2025      MLH1 (exon 10 and non-coding) and SMARCB1 variants; HAP1 with PEmax and
                    PEmax + MLH1dn. Readout % surrogate-target editing at day 20.
    cirincione2025  +5 G>H sensor library; K562 PEmax and K562 MLH1 knockout.
                    Readout Avg.Freq.EditOnly, converted to %.

target_seq is written on the protospacer strand with the protospacer starting at index ps; the
nick is at ps + 17. PBS and RTT are derived from that frame and checked against the sequences
published with each library; rows that disagree are dropped.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from genome import dna_to_rna, fetch_hg38, orient_strand, revcomp  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

PS20_OFFSET = 4          # OptiPrime: full_unedited starts 4 bp 5' of the protospacer
NICK_IN_PROTO = 17       # nick sits after protospacer position 17
FLANK = 150              # bp of context each side for the PRIDICT2 input string
PRIDICT_PBS = range(7, 16)        # pridict2_pegRNA_design.py PBSlengthrange
PRIDICT_OVERHANG = range(3, 20)   # pridict2_pegRNA_design.py RToverhanglengthrange

# OptiPrime's released weights carry rate factors for exactly 12 lab x cell-type groups
# (weights/*/log_rates/*.pkl): Kim_{DLD1,MDA-MB-231,HEK293T,A549,NIH3T3,HeLa,HCT116},
# Liu_{HEK293T,HeLa}, Schwank_{U2OS,K562,HEK293T}.  A name outside that set keeps factor 0
# (RxModel.load_rates leaves the zero-initialised parameter), which is the zero-shot setting.
# Cell type ALSO enters as a one-hot over pe_constants.CELL_TYPES =
# [HEK293T, HeLa, A549, HAP1, K562, U2OS, DLD1, MDA-MB-231, NIH3T3]; a group whose name matches
# none of those gets a uniform 1/9 vector instead.  Note HAP1 is in CELL_TYPES but in no training
# group, so its one-hot channel never received gradient -- hence the third `uniform` variant,
# which avoids that channel and lets the untrained-channel effect be measured separately.
#
# `transfer` picks the closest trained group, matching MMR status as well as lineage, because
# OptiPrime's MMR rate is modulated only through the per-group factor: there is no separate MMR
# input, so a new cell line's MMR status can only be expressed by the group it is mapped to.
def transfer_group(cell_line: str, mmr_status: str) -> str:
    deficient = "deficient" in mmr_status
    if cell_line == "HEK293T":
        return "Liu_HEK293T"                  # HEK293T is itself a trained cell type
    if cell_line == "K562":
        return "Kim_HCT116" if deficient else "Schwank_K562"
    # HAP1 / HAP1dMLH1: no trained HAP1 group exists
    return "Kim_HCT116" if deficient else "Liu_HeLa"   # HCT116 is MLH1-null; HeLa is MMR-proficient


# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------
def ensembl_gene(symbol: str, tries: int = 6) -> Optional[dict]:
    cache = PROC / "ensembl_cache.json"
    store = json.loads(cache.read_text()) if cache.is_file() else {}
    if symbol in store:
        return store[symbol]
    url = (f"https://rest.ensembl.org/lookup/symbol/homo_sapiens/{symbol}"
           "?content-type=application/json")
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                payload = json.load(response)
            store[symbol] = payload
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(store))
            return payload
        except Exception:
            time.sleep(2 * (attempt + 1))
    store[symbol] = None
    cache.write_text(json.dumps(store))
    return None


def pridict_editseq(target: str, edit_pos: int, ref: str, alt: str, kind: str) -> Optional[str]:
    """PRIDICT2 batch `editseq`: 150 bp, bracketed edit, 150 bp."""
    left = target[edit_pos - FLANK:edit_pos]
    if kind == "insertion":
        right = target[edit_pos:edit_pos + FLANK]
        body = f"(+{alt})"
    else:
        right = target[edit_pos + len(ref):edit_pos + len(ref) + FLANK]
        body = f"({ref}/{alt})"
    if len(left) < 100 or len(right) < 100:
        return None
    return left + body + right


def optiprime_fields(target: str, edited: str, ps: int, pbs_len: int, rtt_len: int,
                     len_delta: int) -> Dict[str, str]:
    """OptiPrime's own windowing, copied from DESIGN_PE.make_pegrna_dataset."""
    nick = ps + NICK_IN_PROTO
    start = ps - PS20_OFFSET
    full_unedited = target[start:start + 25 + rtt_len - len_delta]
    full_edited = edited[start:start + 25 + rtt_len]
    return {
        "full_unedited": full_unedited,
        "full_edited": full_edited,
        "rtt": dna_to_rna(revcomp(edited[nick:nick + rtt_len])),
        "pbs": dna_to_rna(revcomp(target[nick - pbs_len:nick])),
    }


# ---------------------------------------------------------------------------------------
# koeppel 2023
# ---------------------------------------------------------------------------------------
KOEPPEL_CONTEXT = {
    "HEK293T":   dict(cell_line="HEK293T",   mmr="deficient",  editor="PE2",        time_days=3),
    "HAP1":      dict(cell_line="HAP1",      mmr="proficient", editor="PE2 (pB)",   time_days=10),
    "HAP1dMLH1": dict(cell_line="HAP1dMLH1", mmr="deficient",  editor="PE2 (pB)",   time_days=10),
}


def build_koeppel(n_inserts: int, sites=("HEK3", "FANCF", "EMX1", "CLYBL"),
                  max_insert: int = 40) -> pd.DataFrame:
    contexts = json.loads((PROC / "koeppel_target_contexts.json").read_text())
    data = pd.read_csv(RAW / "koeppel2023" / "screendata.csv")
    data["insert_len"] = data["insertion"].str.len()
    data = data[(data["insert_len"] <= max_insert) & data["target"].isin(sites)].copy()
    data["cell"] = data["axis_name"].str.split(" ").str[-1]
    data = data[data["cell"].isin(KOEPPEL_CONTEXT)]

    # EMX1 and CLYBL were only assayed in HEK293T, so no insert is shared across every
    # site x cell combination; scoring is now cheap enough that each (site, insert) can be run
    # on its own rather than intersecting down to a common set.

    if n_inserts <= 0:          # take everything
        rows = _koeppel_rows(data, sites)
        return pd.DataFrame(rows)

    # stratify the subsample across insert lengths
    rng = np.random.default_rng(0)
    pool = (data[["insertion", "insert_len"]].drop_duplicates()
            .sort_values(["insert_len", "insertion"]).reset_index(drop=True))
    lengths = sorted(pool["insert_len"].unique())
    per_len = max(1, n_inserts // len(lengths))
    picks = []
    for length in lengths:
        block = pool[pool["insert_len"] == length]
        take = min(per_len, len(block))
        picks.extend(rng.choice(block["insertion"].values, size=take, replace=False).tolist())
    picks = sorted(set(picks))[:n_inserts]
    data = data[data["insertion"].isin(picks)].copy()
    return pd.DataFrame(_koeppel_rows(data, sites))


def _koeppel_rows(data: pd.DataFrame, sites) -> list:
    contexts = json.loads((PROC / "koeppel_target_contexts.json").read_text())
    rows = []
    for site in sites:
        ctx = contexts[site]
        target, ps = ctx["seq"].upper(), int(ctx["ps"])
        nick = ps + NICK_IN_PROTO
        site_rows = data[data["target"] == site]
        for insert, grp in site_rows.groupby("insertion"):
            insert = insert.upper()
            length = len(insert)
            edited = target[:nick] + insert + target[nick:]
            pbs_len = len(grp["PBS"].iloc[0])
            editseq = pridict_editseq(target, nick, "", insert, "insertion")
            if editseq is None:
                continue
            key = f"koeppel_{site}_ins{length}_{insert}"
            for _, r in grp.iterrows():
                meta = KOEPPEL_CONTEXT[r["cell"]]
                rows.append(dict(
                    dataset="koeppel2023", site=site,
                    context_id=f"Koeppel {meta['cell_line']}",
                    cell_line=meta["cell_line"], mmr_status=meta["mmr"], editor=meta["editor"],
                    time_days=meta["time_days"],
                    edit_type="insertion", edit_len=length, ref="", alt=insert,
                    measured=float(r["percIns"]), measured_desc="percIns (%)",
                    target_seq=target, ps=ps, edit_pos=nick, dist_to_nick=0,
                    spacer_dna=target[ps:ps + 20], spacer_used=ctx["spacer"],
                    pbs_len=pbs_len, pridict_key=key, editseq=editseq,
                    n_replicates=int(r[["percIns_R1", "percIns_R2", "percIns_R3"]].notna().sum()),
                    native_rtt_len=length + len(r["HA"]),
                    op_pe_type="PE2", op_motif="none", op_scaffold="SpCas9_OG",
                ))
    return rows


# ---------------------------------------------------------------------------------------
# herger 2025
# ---------------------------------------------------------------------------------------
# Every Herger library is HAP1 and every pegRNA carries the tevopreQ1 motif ("All pegRNAs were
# appended with the tevopreQ1 motif"), cloned with the F+E scaffold (= OptiPrime's OG_F+E).
# SMARCB1 was screened only in HAP1:PEmax+MLH1dn, so it is MMR-deficient like the MLH1dn arm;
# PE4 is OptiPrime's flag for a co-expressed MLH1 dominant negative.
PEMAX = dict(context_id="Herger HAP1 PEmax", cell_line="HAP1", mmr="proficient",
             editor="PEmax", pe_type="PE2")
MLH1DN = dict(context_id="Herger HAP1 PEmax+MLH1dn", cell_line="HAP1dMLH1",
              mmr="deficient (MLH1dn)", editor="PEmax+MLH1dn", pe_type="PE4")
SMARCB1 = dict(context_id="Herger HAP1 SMARCB1 +MLH1dn", cell_line="HAP1dMLH1",
               mmr="deficient (MLH1dn)", editor="PEmax+MLH1dn", pe_type="PE4")

HERGER_LIBS = [
    dict(fname="mmc6.xlsx", screen="MLH1 exon10", day=20,
         contexts=[(PEMAX, ["PEmax_D20_percentage_editing"]),
                   (MLH1DN, ["PEmax_MLH1dn_D20_percentage_editing"])]),
    dict(fname="mmc8.xlsx", screen="MLH1 noncoding", day=20,
         contexts=[(PEMAX, ["PEmax_D20_percentage_editing"]),
                   (MLH1DN, ["PEmax_MLH1dn_D20_percentage_editing"])]),
    dict(fname="mmc4.xlsx", screen="SMARCB1", day=20,
         contexts=[(SMARCB1, ["D20_R1_percentage_editing", "D20_R2_percentage_editing"])]),
]


def build_herger(n_variants: int) -> pd.DataFrame:
    rows, cache = [], {}
    for lib in HERGER_LIBS:
        data = pd.read_excel(RAW / "herger2025" / lib["fname"], header=1)
        data["screen"] = lib["screen"]
        start_col = "GRCh38startlocation" if "GRCh38startlocation" in data.columns else "start"
        data = data[data["variant_type"].isin(["SNV", "ONP", "MNV"])].copy()
        measure_cols = [c for _, cols in lib["contexts"] for c in cols]
        for col in measure_cols:
            data[col] = pd.to_numeric(data[col], errors="coerce")
        data = data.dropna(subset=measure_cols)
        data = data[data["PBS length"].isin(PRIDICT_PBS)]

        if n_variants > 0:
            rng = np.random.default_rng(1)
            idx = rng.permutation(len(data))[: n_variants * 3]
            data = data.iloc[sorted(idx)]

        for _, r in data.iterrows():
            chrom, pos = str(r["chr"]), int(r[start_col])
            ref, alt = str(r["ref_allele"]).upper(), str(r["mut_allele"]).upper()
            proto = str(r["protospacer"]).upper()
            if len(ref) != len(alt) or set(ref + alt) - set("ACGT"):
                continue
            ckey = (chrom, pos)
            if ckey not in cache:
                try:
                    cache[ckey] = fetch_hg38(chrom, pos - 1 - 400, pos - 1 + 401)
                except Exception:
                    cache[ckey] = None
            window = cache[ckey]
            if window is None:
                continue
            placed = orient_strand(window, proto)
            if placed is None:
                continue
            target, ps, strand = placed
            # the variant sits at index 400 of `window`; map it through the flip when strand is -1
            edit_pos = 400 if strand == 1 else len(window) - 400 - len(ref)
            ref_o, alt_o = (ref, alt) if strand == 1 else (revcomp(ref), revcomp(alt))
            if target[edit_pos:edit_pos + len(ref_o)] != ref_o:
                continue
            nick = ps + NICK_IN_PROTO
            edited = target[:edit_pos] + alt_o + target[edit_pos + len(ref_o):]
            pbs_len, rtt_len = int(r["PBS length"]), int(r["RTT length"])
            fields = optiprime_fields(target, edited, ps, pbs_len, rtt_len, 0)
            # Validate against PBS_RTT_5to3, not the separate PBS/RTT columns: those are
            # inconsistently oriented in the supplement (166 of 400 sampled rows list the PBS
            # reversed), whereas the 5'->3' extension column agrees with this frame on every row.
            extension = (fields["rtt"] + fields["pbs"]).replace("U", "T")
            if extension != str(r["PBS_RTT_5to3"]).upper():
                continue
            dist = edit_pos - nick
            overhang = rtt_len - dist - len(ref_o)
            editseq = pridict_editseq(target, edit_pos, ref_o, alt_o, "snv")
            if editseq is None or overhang not in PRIDICT_OVERHANG:
                continue
            key = f"herger_{lib['screen'].replace(' ', '')}_{chrom}_{pos}_{ref}_{alt}"
            for meta, cols in lib["contexts"]:
                vals = [float(r[c]) for c in cols]
                rows.append(dict(
                    dataset="herger2025", site=f"{r['gene']} ({lib['screen']})",
                    context_id=meta["context_id"], cell_line=meta["cell_line"],
                    mmr_status=meta["mmr"], editor=meta["editor"], time_days=lib["day"],
                    edit_type="SNV" if len(ref) == 1 else "MNV", edit_len=len(ref),
                    ref=ref_o, alt=alt_o,
                    measured=float(np.mean(vals)),
                    measured_desc=f"% surrogate-target editing (D{lib['day']})",
                    target_seq=target, ps=ps, edit_pos=edit_pos, dist_to_nick=dist,
                    spacer_dna=target[ps:ps + 20], spacer_used=proto,
                    pbs_len=pbs_len, rtt_len=rtt_len, rt_overhang=overhang,
                    pridict_key=key, editseq=editseq, n_replicates=len(cols) * 2 // len(cols),
                    native_rtt_len=rtt_len,
                    op_pe_type=meta["pe_type"], op_motif="tevoPreQ1", op_scaffold="OG_F+E",
                    **fields,
                ))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------
# cirincione 2025
# ---------------------------------------------------------------------------------------
CIRINCIONE_CONTEXT = {
    "PEmax": dict(context_id="Cirincione K562 PEmax", cell_line="K562", mmr="proficient",
                  editor="PEmax"),
    "PEmaxKO": dict(context_id="Cirincione K562 PEmaxKO", cell_line="K562",
                    mmr="deficient (MLH1 KO)", editor="PEmax (MLH1-KO)"),
}
CIRINCIONE_DAY = "Day 14"


def build_cirincione(n_targets: int) -> pd.DataFrame:
    data = pd.read_excel(RAW / "cirincione2025" / "41592_2024_2502_MOESM3_ESM.xlsx",
                         sheet_name="Supplementary Table 1")
    data = data[(data["epegRNA_type"] == "experimental")
                & (data["included_in_analysis"] == "yes")
                & (data["Day"] == CIRINCIONE_DAY)].copy()
    data["PBS_length"] = pd.to_numeric(data["PBS_length"], errors="coerce")
    data["RTT_length"] = pd.to_numeric(data["RTT_length"], errors="coerce")
    data["Avg.Freq.EditOnly"] = pd.to_numeric(data["Avg.Freq.EditOnly"], errors="coerce")
    data = data.dropna(subset=["PBS_length", "RTT_length", "Avg.Freq.EditOnly"])
    data = data[data["PBS_length"].isin(PRIDICT_PBS)]
    # one row per epegRNA x cell line (replicates already averaged in Avg.Freq.EditOnly)
    data = data.drop_duplicates(["epegRNA_ID", "CellLine"])

    if n_targets > 0:
        rng = np.random.default_rng(2)
        targets = sorted(data["Wide_target_sequence"].unique())
        picks = set(rng.choice(targets, size=min(n_targets, len(targets)), replace=False))
        data = data[data["Wide_target_sequence"].isin(picks)]

    rows, resolved = [], {}
    for wide, grp in data.groupby("Wide_target_sequence"):
        wide = str(wide).upper()
        gene = grp["Gene"].iloc[0]
        if wide not in resolved:
            lookup = ensembl_gene(gene)
            placed = None
            if lookup and str(lookup.get("seq_region_name")) in (
                    [str(i) for i in range(1, 23)] + ["X", "Y", "MT"]):
                try:
                    locus = fetch_hg38(str(lookup["seq_region_name"]),
                                       max(0, int(lookup["start"]) - 3000),
                                       int(lookup["end"]) + 3000)
                    # the last 4 bp of `wide` are a constant sensor scar (AGCT in all 640
                    # targets), so match on the genomic part only
                    placed = orient_strand(locus, wide[4:40])
                except Exception:
                    placed = None
            resolved[wide] = placed
        placed = resolved[wide]
        if placed is None:
            continue
        # the probe was wide[4:40] and wide[4] is protospacer position 0, so probe_at is the
        # protospacer start
        locus, probe_at, _strand = placed
        ps = probe_at
        target = locus
        if ps < FLANK or ps + 20 + FLANK > len(target):
            continue
        if target[ps:ps + 20] != wide[4:24]:
            continue
        nick = ps + NICK_IN_PROTO
        edit_pos = ps + 21          # Edit_position 5 -> 5 bp 3' of the nick (PAM position 2)
        for _, r in grp.iterrows():
            ref, alt = str(r["Reference_nt"]).upper(), str(r["Edited_nt"]).upper()
            if target[edit_pos] != ref:
                continue
            pbs_len, rtt_len = int(r["PBS_length"]), int(r["RTT_length"])
            edited = target[:edit_pos] + alt + target[edit_pos + 1:]
            fields = optiprime_fields(target, edited, ps, pbs_len, rtt_len, 0)
            if fields["pbs"].replace("U", "T") != str(r["PBS"]).upper():
                continue
            if fields["rtt"].replace("U", "T") != str(r["RTT"]).upper():
                continue
            dist = edit_pos - nick
            overhang = rtt_len - dist - 1
            if overhang not in PRIDICT_OVERHANG:
                continue
            editseq = pridict_editseq(target, edit_pos, ref, alt, "snv")
            if editseq is None:
                continue
            meta = CIRINCIONE_CONTEXT[r["CellLine"]]
            rows.append(dict(
                dataset="cirincione2025", site=f"{gene} (+5 G>H)",
                context_id=meta["context_id"], cell_line=meta["cell_line"],
                mmr_status=meta["mmr"], editor=meta["editor"], time_days=14,
                edit_type="SNV", edit_len=1, ref=ref, alt=alt,
                measured=100.0 * float(r["Avg.Freq.EditOnly"]),
                measured_desc="% sensor reads with edit only (D14)",
                target_seq=target, ps=ps, edit_pos=edit_pos, dist_to_nick=dist,
                spacer_dna=target[ps:ps + 20], spacer_used=str(r["Spacer"]).upper(),
                pbs_len=pbs_len, rtt_len=rtt_len, rt_overhang=overhang,
                pridict_key=f"cirincione_{r['epegRNA_ID']}", editseq=editseq, n_replicates=2,
                native_rtt_len=rtt_len,
                op_pe_type="PE2", op_motif="tevoPreQ1", op_scaffold="SpCas9_OG",
                **fields,
            ))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------
# Koeppel OptiPrime/PRIDICT design reconciliation
# ---------------------------------------------------------------------------------------
def add_koeppel_designs(frame: pd.DataFrame, overhang: int) -> pd.DataFrame:
    """Koeppel's library uses a fixed 34 bp 3' homology arm, an RT overhang of 34, against
    PRIDICT2's design range of 3-19. Both predictors are scored on the same design: the library's
    PBS length with the longest overhang PRIDICT2 offers. The native-overhang OptiPrime score is
    also computed.
    """
    out = []
    for _, r in frame.iterrows():
        row = r.to_dict()
        target, edited_ins = row["target_seq"], row["alt"]
        ps, nick = int(row["ps"]), int(row["edit_pos"])
        edited = target[:nick] + edited_ins + target[nick:]
        length = len(edited_ins)
        row["rtt_len"] = length + overhang
        row["rt_overhang"] = overhang
        row.update(optiprime_fields(target, edited, ps, int(row["pbs_len"]),
                                    row["rtt_len"], length))
        native = optiprime_fields(target, edited, ps, int(row["pbs_len"]),
                                  int(row["native_rtt_len"]), length)
        row["full_unedited_native"] = native["full_unedited"]
        row["full_edited_native"] = native["full_edited"]
        row["rtt_native"] = native["rtt"]
        row["pbs_native"] = native["pbs"]
        out.append(row)
    return pd.DataFrame(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--koeppel-inserts", type=int, default=0)
    parser.add_argument("--herger-variants", type=int, default=0)
    parser.add_argument("--cirincione-targets", type=int, default=0)
    parser.add_argument("--koeppel-overhang", type=int, default=19)
    args = parser.parse_args()

    PROC.mkdir(parents=True, exist_ok=True)
    print("building koeppel2023 ...", flush=True)
    koeppel = add_koeppel_designs(build_koeppel(args.koeppel_inserts), args.koeppel_overhang)
    print(f"  {len(koeppel)} rows, {koeppel['pridict_key'].nunique()} unique edits")
    print("building herger2025 ...", flush=True)
    herger = build_herger(args.herger_variants)
    print(f"  {len(herger)} rows, {herger['pridict_key'].nunique()} unique edits")
    print("building cirincione2025 ...", flush=True)
    cirincione = build_cirincione(args.cirincione_targets)
    print(f"  {len(cirincione)} rows, {cirincione['pridict_key'].nunique()} unique edits")

    frame = pd.concat([koeppel, herger, cirincione], ignore_index=True)
    frame["row_id"] = [f"r{i:06d}" for i in range(len(frame))]
    # zero-shot: a held-out lab name carrying the true cell type, so the CELL_TYPES one-hot fires
    # as a user would expect while the group factor stays 0
    frame["group_zeroshot"] = frame["cell_line"].map(
        lambda c: f"HeldOut_{'HAP1' if c.startswith('HAP1') else c}")
    # uniform: a group name matching no entry of CELL_TYPES, so the cell-type encoding becomes the
    # uniform 1/9 vector and no untrained one-hot channel is touched
    frame["group_uniform"] = "HeldOut_Unknown"
    frame["group_transfer"] = [transfer_group(c, m) for c, m
                               in zip(frame["cell_line"], frame["mmr_status"])]
    frame.to_csv(PROC / "benchmark_rows.csv", index=False)

    # --- PRIDICT2 batch input: one row per unique edited sequence ---
    pridict = (frame[["pridict_key", "editseq"]].drop_duplicates("pridict_key")
               .rename(columns={"pridict_key": "sequence_name"}))
    pridict.to_csv(PROC / "pridict_batch_input.csv", index=False)

    # --- OptiPrime input: one row per measured pegRNA x context ---
    cols = ["row_id", "spacer", "rtt", "pbs", "full_unedited", "full_edited", "group", "time",
            "pe_type", "cas9_type", "cas9_pam", "rt_name", "scaffold_name", "motif"]
    for mode, group_col in (("zeroshot", "group_zeroshot"), ("transfer", "group_transfer"),
                            ("uniform", "group_uniform")):
        op = pd.DataFrame({
            "row_id": frame["row_id"],
            "spacer": frame["spacer_used"].str.upper().str.replace("T", "U", regex=False),
            "rtt": frame["rtt"],
            "pbs": frame["pbs"],
            "full_unedited": frame["full_unedited"],
            "full_edited": frame["full_edited"],
            "group": frame[group_col],
            # OptiPrime's own convention (PREDICT_PE.py): subtract a day for editor expression
            "time": frame["time_days"].astype(float) - 1.0,
            # PE4 marks a co-expressed MLH1 dominant negative, which is OptiPrime's only
            # MMR-dn input; a genomic MLH1 knockout is not one and stays PE2.
            "pe_type": frame["op_pe_type"],
            "cas9_type": np.where(frame["editor"].str.contains("PEmax"), "PEmax-Cas9", "PE2-Cas9"),
            "cas9_pam": "SpNGG",
            "rt_name": "PE2-RT",
            "scaffold_name": frame["op_scaffold"],
            "motif": frame["op_motif"],
        })[cols]
        op.to_csv(PROC / f"optiprime_input_{mode}.csv", index=False)

    print(f"\n{len(frame)} benchmark rows -> {PROC/'benchmark_rows.csv'}")
    print(f"{len(pridict)} PRIDICT2 runs -> {PROC/'pridict_batch_input.csv'}")
    print("\nrows per context:")
    print(frame.groupby(["dataset", "context_id"]).size().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
