# Benchmark and figure reproduction

This directory supplies the current Figure 3–6 source tables, plotting code,
matched compound–gene splits, and extended toxicity/PRISM comparisons.
The frozen input arrays are distributed in the
[benchmark-inputs release](https://github.com/sundezhi3799/CGP-Align/releases/tag/benchmark-inputs-20261112).
Third-party inputs retain the terms described in `INPUT_ATTRIBUTION.md`.

## Prepared inputs

From the repository root:

```bash
python scripts/download_data.py --manifest configs/downloads/benchmark_inputs_20261112.json --output ../cgp-benchmarks --groups relation-features extended-benchmark-inputs
```

The manifest records SHA-256 checksums for both archives and every extracted file.
Use the environment in `requirements-downstream.txt`.

The optional `nyan-matched` group contains three trained NYAN alignment
checkpoints, frozen NYAN features, evaluation embeddings, ranks and provenance:

```bash
python scripts/download_data.py --manifest configs/downloads/benchmark_inputs_20261112.json --output ../cgp-benchmarks --groups nyan-matched
```

## Compound–gene relation prediction

```bash
python reproduction/relation_benchmark/run_interaction.py --features ../cgp-benchmarks/features --output ../cgp-results/relations32 --dimension 32 --workers 1
```

Use a separate output folder and `--dimension 64` for the sensitivity analysis.
`--methods RDKit` and `--split broad_31_dgidb` select a small reproduction run.
The supplied 30 splits cover five held-out annotation sources, three seeds,
and two relation graphs. Each partition has equal positive and unlabelled-control
counts with exactly matched compound and gene marginals. Pairs are disjoint;
individual compounds and genes can recur across partitions. The two relation
graphs overlap and are evaluated separately.

Imputation, scaling and PCA are fitted to unique training entities. The classifier
uses all cross-modal products and main effects, with fixed logistic-regression
C=1. The main comparison uses 13 molecular representations with a common ESM2
gene representation; two additional CGP-Align gene-feature controls are also
included. Published source tables are in `figures/figure4/source_data/`.

### Held-out compounds and genes (Figure 4d and Supplementary Figure S8)

Run the checks from the repository root with NumPy and pandas. No model download
is needed for these checks.

```bash
python reproduction/relation_benchmark/generalization/check_overlap.py
python reproduction/relation_benchmark/generalization/verify_splits.py
```

The first command recalculates the overlap of the downstream compounds with
the encoder splits. The second checks 90 split files, including control matching,
disjoint groups, the reported counts and split hashes in all 1,170 score rows.
The [split guide](relation_benchmark/generalization/README.txt) describes
the three test populations. To refit the 13 common-ESM2 classifiers using the
downloaded relation features, run:

```bash
python reproduction/relation_benchmark/generalization/train.py --features ../cgp-benchmarks/features --output ../cgp-results/generalization --workers 1
```

This writes per-model scores and a combined `metrics.csv`. The unseen subset
uses predictions from the corresponding fitted compound-held-out classifier.
The reference table is [metrics.csv](figures/figure4/source_data/metrics.csv).

## Replicate retrieval (Supplementary Figure S5 and Supplementary Table 3)

The plotting command below starts from 100 draws per seed in
[figureS5](figures/figureS5/). For each perturbation, the within-batch
query comes from a different plate. Both queries share a destination
gallery with one positive and the same non-matches. Only compounds have
profiles from multiple sources. Scores are averaged over matched pairs
within each entity, then over entities, draws and training runs.

To regenerate draws, use the main model environment and the three joint
checkpoints and prepared seed directories described in the
[main README](../README.md). The included plates.csv contains JUMP plate metadata
(`Metadata_Source`, `Metadata_Plate`, `Metadata_Batch`) from the
[JUMP metadata collection](https://github.com/jump-cellpainting/datasets).
The bundled original_indices.npz restores the entity indices used to order
the galleries before random sampling. Keep the released replicate order.

```bash
python reproduction/batch_retrieval/run.py --artifacts ../cgp-data --output ../cgp-results/batch
```

The output includes encoded profiles, paired-query audit files, `draws.csv`
and `per_run.csv`. The reference plots use the archived draws.

## Thirty toxicity endpoints

```bash
python reproduction/encoding/run_tox30.py --inputs ../cgp-benchmarks --output ../cgp-results/tox30 --preflight-only
python reproduction/encoding/run_tox30.py --inputs ../cgp-benchmarks --output ../cgp-results/tox30 --workers 1
```

Nine representations use the same two repeats of five outer scaffold folds.
Four ExtraTrees configurations are selected by pooled inner-fold AUROC using
two inner scaffold folds. AUPRC is computed as average precision on pooled
outer-fold predictions, averaged across repeats, then equally across endpoints.
RDKit features precede embedding features in concatenated toxicity inputs.
The preflight checks all 300 outer partitions and 600 inner partitions against
the supplied assignments. The complete run fits 24,300 classifiers.

## Five focused toxicity endpoints and PRISM

Download the original `downstream-inputs` and `downstream-embedding-cache` groups
as described in the main README, then run:

```bash
python reproduction/encoding/run_quick_benchmarks.py --inputs ../cgp-extras/downstream --features ../cgp-benchmarks/baseline_features --embeddings ../cgp-extras/embeddings --output ../cgp-results/extended --task all
```

This adds ChemBERTa and MoLFormer comparisons and checks the unchanged RDKit
toxicity and CGP-Align PRISM results. The five-endpoint comparison uses the
original stratified folds and fixed classifier settings; it is separate from
the nested 30-endpoint benchmark. Current combined results, including the
original methods, are in `figures/summary/`.

Downstream MoLFormer features use deterministic evaluation. The earlier matched
retrieval benchmark uses its originally encoded features, preserving the reported
comparison. `provenance/` contains the original encoding and job scripts, including
optional third-party inputs. See [provenance](provenance/README.md).

### Structural alerts (Figure 5f)

Run the paired bootstrap from the repository root with Python and NumPy:

```bash
python reproduction/figures/figure5/scripts/figure5f_bootstrap.py
```

The input `figure5f_endpoint_metrics.csv` in `figures/figure5/source_data/`
contains five endpoints, five repeats and three models. Lift@50 divides the
positive fraction among the 50 highest out-of-fold scores by the endpoint
prevalence. The script averages repeats for each endpoint and compares
CGP-Align plus alerts with CGP-Align alone. It resamples the five paired
differences 20,000 times to estimate percentile confidence intervals.
See `figure5f_endpoint_differences.csv` and `figure5f_paired_bootstrap.csv`.
The error bars in the figure show standard errors across repeats after
averaging endpoints within each repeat.

## Figures

Run these commands from the repository root. Install Arial, R packages
`ggplot2`, `dplyr`, `tidyr`, `patchwork`, `scales`, `png`, `gtable`,
`svglite`, `ragg`, `ggrepel` and either the `rsvg-convert` executable
(on PATH or set `RSVG_CONVERT`) or the R package `rsvg`.

```bash
Rscript scripts/plot_figure3.R ../cgp-results/figure3
Rscript reproduction/figures/figureS5/plot.R ../cgp-results/figureS5
Rscript scripts/plot_figure4.R ../cgp-results/figure4
Rscript reproduction/figures/figure4/supplementary_S6_S7.R ../cgp-results/figure4
Rscript scripts/plot_figure5.R ../cgp-results/figure5
Rscript scripts/plot_figure6.R ../cgp-results/figure6
```

Figure 4 includes the held-out entity comparison in panel d. Supplementary
Figures S6 and S7 show the mapped embeddings and dimensionality sensitivity.
Figure 4 also exports Supplementary Figure S8. Figure 5 exports the AUROC
comparisons in Supplementary Figures S9 and S10. Figure 6 shows U2OS
response comparisons (b–d), cross-cell-line enrichment and retention (e,f)
and the exploratory shared-gene example (g).

For full-gallery retrieval in Figure 3d, Hit@k is the fraction of queries
with at least one positive in the first k ranks. Earlier exports used the key
`Recall@k` for this quantity. The random baseline averages per-query hit
probabilities under uniform sampling without replacement.

The retrieval controls correspond to Supplementary Figure S3. The supervised
relation scores are part of Supplementary Table 5. Supplementary Table 6
contains 270 rows covering 30 toxicity endpoints and nine representations.
The R scripts read the published source tables without retraining models.
