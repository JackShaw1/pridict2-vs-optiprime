#!/usr/bin/env python
"""Score an arbitrary set of pegRNAs with OptiPrime.

Reuses OptiPrime's own featurisation (format_pe_df and the RxInput feature classes) and reaction
model.

Input CSV must have: row_id, spacer, rtt, pbs, full_unedited, full_edited
Optional (defaults in brackets): group [NO_GROUP], time [4.0], pe_type [PE2],
    cas9_type [PE2-Cas9], cas9_pam [SpNGG], rt_name [PE2-RT], scaffold_name [SpCas9_OG],
    motif [tevoPreQ1], linker ['']

Sequence conventions (from OptiPrime's DESIGN_PE.py / pe_constants.PS20_OFFSET = 4):
    full_unedited = 4 bp pad + 20 bp protospacer + downstream genomic, truncated to
                    (25 + len(rtt) - length_delta)
    full_edited   = same window carrying the edit, truncated to (25 + len(rtt))
    spacer/rtt/pbs are given 5'->3' as RNA or DNA (T is converted to U internally).

Output CSV: row_id, optiprime_edited (mean over weight dirs), optiprime_unedited,
    optiprime_edited_m{i} per weight dir.
"""
from __future__ import annotations

import argparse
import functools
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------------------
# Environment setup: OptiPrime imports its own modules by top-level name (`reaction.*`,
# `scripts.*`), so its source root has to be on sys.path.
# --------------------------------------------------------------------------------------
def bootstrap(optiprime_src: Path) -> None:
    optiprime_src = optiprime_src.resolve()
    if str(optiprime_src) not in sys.path:
        sys.path.insert(0, str(optiprime_src))


def patch_rs3() -> None:
    """Make Rule Set 3 usable and fast.

    Two problems with the shipped RuleSet3.pkl:
      1. It was pickled from LightGBM 3.x; LightGBM >= 4 reads `_n_classes` during predict and
         the attribute is absent, raising TypeError.  For an LGBMRegressor it is 1.  Verified
         that with it set, `model.predict(X)` reproduces `model.booster_.predict(X)` exactly.
      2. `rs3.seq.predict_seq` calls `load_seq_model()` (a joblib.load off disk) on *every*
         call, and OptiPrime calls it once per unique spacer.  Cache the loaded model.
    """
    import rs3.seq as rs3_seq

    original_load = rs3_seq.load_seq_model

    @functools.lru_cache(maxsize=1)
    def cached_load():
        model = original_load()
        if getattr(model, "_n_classes", None) is None:
            model._n_classes = 1
        return model

    rs3_seq.load_seq_model = cached_load


# --------------------------------------------------------------------------------------
# Model construction
# --------------------------------------------------------------------------------------
def build_model(dataset, rx_graph, weight_dirs: List[str], max_u_len: int, max_e_len: int):
    import json

    from jax.random import PRNGKey

    from reaction.rx_model import RxModel
    from reaction.rx_module import RxModule
    from reaction.models import FlaxRateModel, LinearRateModel, SharedFlaxRateModel
    from reaction.utils import get_param_sizes
    from scripts.pe.models import EditModel, PegRNAMLP, SynModel
    from scripts.pe.pe_inputs import PE_ON_INPUTS, SYN_INPUTS, EDIT_INPUTS, MMR_INPUTS

    rate_inputs = {
        "pe_on": PE_ON_INPUTS,
        "syn": SYN_INPUTS,
        "muts_off": EDIT_INPUTS,
        "rep_u": EDIT_INPUTS,
        "rep_e": EDIT_INPUTS,
        "mmr": MMR_INPUTS,
    }

    with (Path(weight_dirs[0]).resolve() / "metadata.json").open() as handle:
        metadata = json.load(handle)

    hetformer = EditModel(**metadata["edit_hparams"], max_u_len=max_u_len, max_e_len=max_e_len)
    # `rep_u` is the shared HetFormer trunk; rep_e / muts_off read different output heads of it
    # (out_index), and all three load from rep_u_weights.bin.  This mirrors PREDICT_PE.py.
    rate_models: Dict[str, object] = {
        "pe_on": FlaxRateModel(PegRNAMLP(4, 32), name="pe_on"),
        "syn": FlaxRateModel(SynModel(), name="syn"),
        "mmr": LinearRateModel(name="mmr"),
        "rep_u": SharedFlaxRateModel(hetformer, rngs=["dropout"], name="rep_u", out_index=0),
        "rep_e": SharedFlaxRateModel(hetformer, rngs=["dropout"], name="rep_u", out_index=1),
        "muts_off": SharedFlaxRateModel(hetformer, rngs=["dropout"], name="rep_u", out_index=2),
    }
    key0 = PRNGKey(0)
    for name, rate_model in rate_models.items():
        rate_model.init(inputs=dataset.get_inputs(rate_inputs[name], 0), key=key0)

    rx_module = RxModule(
        rx_graph=rx_graph,
        param_sizes=get_param_sizes(rx_graph, dataset),
        init_name="unedited",
        num_groups=len(dataset.groups),
    )
    model = RxModel(rx_graph=rx_graph, rx_module=rx_module, models=rate_models)
    model.init_rates()
    input_idxs = {k: dataset.get_input_idxs(rate_inputs[k]) for k in rate_models}
    return model, input_idxs, rate_inputs


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--optiprime-src", required=True, type=Path)
    parser.add_argument("--weight-dirs", nargs="+", required=True)
    parser.add_argument("--rx-graph", default=None,
                        help="Defaults to <optiprime-src>/graphs/pe_model.rx")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-u-len", type=int, default=0,
                        help="Pad the unedited encoding to this length. 0 = use batch max. Set "
                             "a fixed value so scores do not depend on batch composition.")
    parser.add_argument("--max-e-len", type=int, default=0, help="Same, for the edited encoding.")
    parser.add_argument("--cache-dir", default=None,
                        help="Directory for OptiPrime's feature disk-cache. Reused across runs.")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(levelname)s %(message)s")

    bootstrap(args.optiprime_src)
    patch_rs3()

    from functools import partial

    import jax.numpy as jnp
    from jax import jit, vmap

    from reaction.rx_dataset import RxDataset
    from reaction.rx_graph import read_rxfile
    from scripts.utils import deterministic_hash
    from scripts.pe.pe_inputs import (PE_ON_INPUTS, SYN_INPUTS, EDIT_INPUTS, MMR_INPUTS,
                                      UneditedEncoding, EditedEncoding, HetBPP)
    from scripts.pe.pe_utils import format_pe_df

    all_inputs = PE_ON_INPUTS + SYN_INPUTS + EDIT_INPUTS + MMR_INPUTS

    rx_path = Path(args.rx_graph) if args.rx_graph else args.optiprime_src / "graphs" / "pe_model.rx"
    rx_graph = read_rxfile(rx_path.resolve())
    edited_idx = rx_graph.obs_names.index("edited")
    unedited_idx = rx_graph.obs_names.index("unedited")

    raw = pd.read_csv(args.input)
    required = ["row_id", "spacer", "rtt", "pbs", "full_unedited", "full_edited"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        parser.error(f"input is missing required column(s): {missing}")
    row_ids = raw["row_id"].tolist()

    def preprocess(path, frame: pd.DataFrame) -> pd.DataFrame:
        frame = format_pe_df(path, frame)
        frame["spacer_hash"] = frame["spacer"].apply(deterministic_hash)
        frame["pegrna_hash"] = frame["pegrna"].apply(deterministic_hash)
        frame["edit_hash"] = frame["min_edit"].apply(deterministic_hash)
        return frame

    cache_root = Path(args.cache_dir) if args.cache_dir else Path(tempfile.mkdtemp(prefix="op_cache_"))
    cache_root.mkdir(parents=True, exist_ok=True)
    json_path = cache_root / "rx_meta.json"
    json_path.unlink(missing_ok=True)  # rate/observable metadata must match this input

    dataset = RxDataset(
        df=raw.copy(),
        rate_plates=rx_graph.plate_names,
        observables=rx_graph.obs_names,
        json_path=json_path,
        preprocess_fn=preprocess,
        rx_inputs=all_inputs,
        multiprocess=False,
        verbose=not args.quiet,
    )
    if len(dataset) != len(raw):
        raise RuntimeError(
            f"format_pe_df dropped rows ({len(raw)} in, {len(dataset)} out); check for NaNs in "
            "spacer/rtt/pbs/full_unedited/full_edited."
        )

    # Pad the sequence encodings to fixed lengths so a row's score does not depend on which
    # other rows happen to share its batch.
    data_u = int(dataset.df["full_unedited"].str.len().max())
    data_e = int(dataset.df["full_edited"].str.len().max())
    max_u_len = max(args.max_u_len, data_u)
    max_e_len = max(args.max_e_len, data_e)
    if max_u_len > data_u or max_e_len > data_e:
        UneditedEncoding.set_max_len(dataset._cache, max_u_len)
        EditedEncoding.set_max_len(dataset._cache, max_e_len)
        HetBPP.set_max_lens(dataset._cache, max_u_len, max_e_len)
    logging.info("encoding lengths: max_u_len=%d max_e_len=%d", max_u_len, max_e_len)

    model, input_idxs, rate_inputs = build_model(dataset, rx_graph, args.weight_dirs,
                                                 max_u_len, max_e_len)

    from reaction.utils import get_param_idxs

    full_rate_idxs = get_param_idxs(rx_graph, dataset)
    full_rtt_lens = dataset.df["rtt"].str.len().values
    full_group_idx = dataset.df["group_idx"].to_numpy(dtype=np.uint32)
    full_times = dataset.df["time"].to_numpy(dtype=np.float32)

    apply_fn = jit(vmap(partial(model.full_apply, rngs=None, deterministic=True),
                        in_axes=[None, None, 0, 0, 0, 0, 0, 0]))

    n_rows = len(dataset)
    n_models = len(args.weight_dirs)
    preds = np.zeros((n_models, n_rows, len(rx_graph.obs_names)), dtype=np.float32)

    for w_i, weight_dir in enumerate(args.weight_dirs):
        model.load_full(Path(weight_dir).resolve(), dataset)
        rate_params = model._rate_vars
        model_params = {m.name: m.model_vars for m in model.models.values()}
        for start in range(0, n_rows, args.batch_size):
            stop = min(start + args.batch_size, n_rows)
            idx = slice(start, stop)
            size = stop - start
            inputs = {k: dataset.get_inputs(rate_inputs[k], idx) for k in model.models}
            rate_idxs = {k: v[idx] for k, v in full_rate_idxs.items()}
            rtt_lens = full_rtt_lens[idx]
            group_idxs = full_group_idx[idx]
            times = full_times[idx]
            pad = args.batch_size - size
            if pad > 0:  # keep a single jit-compiled shape
                inputs = {k: [jnp.pad(x, [(0, pad)] + (x.ndim - 1) * [(0, 0)]) for x in v]
                          for k, v in inputs.items()}
                rate_idxs = {k: jnp.pad(v, (0, pad)) for k, v in rate_idxs.items()}
                rtt_lens = np.pad(rtt_lens, (0, pad))
                group_idxs = np.pad(group_idxs, (0, pad))
                times = np.pad(times, (0, pad))
            batch_preds, _ = apply_fn(rate_params, model_params, inputs, rate_idxs, {},
                                      {"syn": rtt_lens}, group_idxs, times)
            preds[w_i, start:stop, :] = np.asarray(batch_preds)[:size, :]
        logging.info("scored %d rows with %s", n_rows, weight_dir)

    out = pd.DataFrame({"row_id": row_ids})
    for w_i, weight_dir in enumerate(args.weight_dirs):
        out[f"optiprime_edited_m{w_i}"] = preds[w_i, :, edited_idx]
    out["optiprime_edited"] = preds[:, :, edited_idx].mean(axis=0)
    out["optiprime_unedited"] = preds[:, :, unedited_idx].mean(axis=0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {len(out)} predictions to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
