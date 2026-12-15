"""Cached hg38 sequence access via the UCSC REST API, plus small sequence helpers."""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache" / "hg38"
_COMP = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def revcomp(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


def dna_to_rna(seq: str) -> str:
    return seq.upper().replace("T", "U")


def fetch_hg38(chrom: str, start: int, end: int, genome: str = "hg38") -> str:
    """Return the + strand sequence for [start, end) using UCSC 0-based half-open coords."""
    if not chrom.startswith("chr"):
        chrom = f"chr{chrom}"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{genome}_{chrom}_{start}_{end}.txt"
    if cache_file.is_file():
        return cache_file.read_text().strip()
    params = urllib.parse.urlencode({"genome": genome, "chrom": chrom,
                                     "start": start, "end": end})
    url = f"https://api.genome.ucsc.edu/getData/sequence?{params}"
    last_err: Optional[Exception] = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                payload = json.load(response)
            seq = payload["dna"].upper()
            if len(seq) != end - start:
                raise RuntimeError(f"UCSC returned {len(seq)} bp, expected {end - start}")
            cache_file.write_text(seq)
            return seq
        except Exception as exc:  # network flakiness / rate limiting
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"failed to fetch {chrom}:{start}-{end}: {last_err}")


def orient_strand(haystack: str, probe: str):
    """Return (oriented_sequence, probe_index, strand) where strand is +1/-1, or None.

    The oriented sequence is `haystack` flipped if necessary so that `probe` reads forward.
    Requires a unique match; returns None otherwise.
    """
    haystack = haystack.upper()
    probe = probe.upper()
    if haystack.count(probe) == 1:
        return haystack, haystack.find(probe), 1
    flipped = revcomp(haystack)
    if flipped.count(probe) == 1:
        return flipped, flipped.find(probe), -1
    return None


def locate(haystack: str, needle: str) -> tuple[int, int]:
    """Find `needle` in `haystack` on either strand.

    Returns (index, strand) with strand +1 if found as given, -1 if found as the reverse
    complement (index is then into the reverse complement of `haystack`).  Raises if the
    match is absent or ambiguous.
    """
    haystack = haystack.upper()
    needle = needle.upper()
    fwd = [i for i in _find_all(haystack, needle)]
    rc_hay = revcomp(haystack)
    rev = [i for i in _find_all(rc_hay, needle)]
    if len(fwd) + len(rev) != 1:
        raise ValueError(f"expected exactly 1 match for {needle}, got {len(fwd)} fwd / {len(rev)} rev")
    if fwd:
        return fwd[0], 1
    return rev[0], -1


def _find_all(haystack: str, needle: str):
    start = haystack.find(needle)
    while start != -1:
        yield start
        start = haystack.find(needle, start + 1)
