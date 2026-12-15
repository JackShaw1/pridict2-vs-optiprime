# PRIDICT2.0 vs OptiPrime on held-out cell contexts

**PRIDICT2.0** and **OptiPrime** predict prime-editing efficiency from a pegRNA and its target. Both report strong accuracy on held-out splits from data collected in their own study, but it
remains unclear which performs better on data from studies unseen by both. Here, PRIDICT2.0 and OptiPrime are run
locally on every measured pegRNA from three independent studies — **38,279 measurements across
eight cell × mismatch-repair × editor contexts** — alongside a neural network trained directly on
data from those studies.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the figures

```bash
# Figure 1 — published tools vs the reference network
python scripts/train_nn.py             # -> results/nn_oof_predictions.csv
python scripts/compare_nn.py           # -> results/per_context_rho.csv, per_locus_rho.csv
python scripts/compare_tools.py        # -> results/head_to_head.csv
python scripts/make_figures.py         # -> results/figures/fig1_*

# Figure 2a — do transcriptomic profiles help to generalize across cell types?
python scripts/loco_abundance.py --spacers-only    # -> results/loco_abundance_spacers.csv
python scripts/loco_abundance.py --novel-spacers   # -> results/loco_abundance_novel.csv
python scripts/plot_abundance_effect.py            # -> results/figures/fig2a_*

# Figure 2b — does our neural network prioritize genes with known roles in the prime editing mechanism?
python scripts/gene_ko_simulation.py   # -> results/gene_ko_simulation.csv
python scripts/plot_gene_ko.py         # -> results/figures/fig2b_*
```

These read the two pre-processed tables in `data/processed/`, which were built from `data/raw/` by `build_benchmark.py` → `pridict_score.py` /
`optiprime_score.py` → `merge_scores.py` → `make_analysis_table.py` (plus `build_deepprime.py`
for the DeepPrime training set and `fetch_hpa*.py` for the abundance panels), so reproducing the
pre-processing means running those in order, which additionally requires local installs of
PRIDICT2.0 and OptiPrime, the packages `openpyxl`, `jax`, `flax` and `lightgbm`, and network
access to the UCSC REST API for hg38 context.

## Layout

```
data/processed/benchmark.csv.gz        38,279 pegRNA × context measurements — the analysis table
data/processed/deepprime_train.csv.gz  24,000 DeepPrime rows across 5 cell lines
data/raw/                              the source tables and HPA panels, as downloaded
scripts/                               the scripts above, plus the upstream pipeline
results/                               the tables behind each figure, and the figures
```

## References

- Koeppel J, et al. Prediction of prime editing insertion efficiencies using sequence features and
  DNA repair determinants. *Nat Biotechnol* **41**, 1446–1456 (2023).
  [10.1038/s41587-023-01678-y](https://doi.org/10.1038/s41587-023-01678-y)
- Herger M, et al. High-throughput screening of human genetic variants by pooled prime editing.
  *Cell Genomics* **5**, 100814 (2025).
  [10.1016/j.xgen.2025.100814](https://doi.org/10.1016/j.xgen.2025.100814)
- Cirincione A, et al. A benchmarked, high-efficiency prime editing platform for multiplexed
  dropout screening. *Nat Methods* **22**, 92–101 (2025).
  [10.1038/s41592-024-02502-4](https://doi.org/10.1038/s41592-024-02502-4)
- Yu G, et al. Prediction of efficiencies for diverse prime editing systems in multiple cell types.
  *Cell* **186**, 2256–2272 (2023).
  [10.1016/j.cell.2023.03.034](https://doi.org/10.1016/j.cell.2023.03.034)
- Uhlén M, et al. Tissue-based map of the human proteome. *Science* **347**, 1260419 (2015).
  [10.1126/science.1260419](https://doi.org/10.1126/science.1260419)
- Jin H, et al. Systematic transcriptional analysis of human cell lines for gene expression
  landscape and tumor representation. *Nat Commun* **14**, 5417 (2023).
  [10.1038/s41467-023-41132-w](https://doi.org/10.1038/s41467-023-41132-w)
