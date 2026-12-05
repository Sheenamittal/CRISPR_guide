# CRISPRi Guide Efficiency Bacteria Repository Deep Dive

## 1. Project Overview

This repository is a research workspace for bacterial CRISPRi guide efficiency prediction and guide design. It combines several generations of work:

- Dataset curation and feature engineering for bacterial CRISPRi screens.
- Classical machine learning models that try to separate guide-level effects from gene-level effects.
- MERF-style mixed-effect random forest modeling.
- Deep learning, graph neural network, and ensemble experiments.
- Off-target scoring using both brute-force genome scanning and Bowtie.
- Guide-design scripts that generate candidate guides from a genome and GFF annotation, score them with trained models, and export final predictions.

The repository is not organized as a single clean Python package. It is closer to a research project history: older scripts, newer scripts, notebooks, generated plots, saved model artifacts, logs, and output directories all live together. Many workflows overlap, and several files are experimental variants of the same idea.

The most important conceptual split is:

- `0_Datasets/`, `Step1/`, `3_Segregating_gene_effects/`, `4_Deeplearning/`, and `5_gRNA_design/` represent the older CRISPRi pipeline.
- `Crispri/` contains newer CRISPRi curation, modeling, off-target, GNN, enhanced-model, and ensemble work.
- `crisprCAS9/` contains a newer guide prediction pipeline and MERF feature-tuning code that produced the final guide predictions.
- `final_guide_predictions/` contains generated outputs from the newer guide-design pipeline.

The biological target is guide efficiency, usually represented as `log2FC` or a transformed efficiency/activity value. Many scripts filter to essential genes, remove intergenic guides, use coding-strand guides, and group observations by gene to avoid overestimating performance from guide-level random splits.

## 2. High-Level Data Flow

The intended workflow across the repository can be summarized as:

1. Start from raw CRISPRi guide datasets in `0_Datasets/`.
2. Join guide rows with gene annotations, operon information, gene expression, guide sequence features, GC content, and thermodynamic features.
3. Train models that predict guide activity or log fold-change.
4. Use trained models to score newly designed guides from a genome FASTA and GFF annotation.
5. Export ranked guide predictions, reports, plots, and optional SHAP explanations.

There are multiple versions of this flow:

- The older CRISPRi flow uses `Step1/features.py`, `3_Segregating_gene_effects/MERF_crispri.py`, and `5_gRNA_design/CRISPRi_design_MERF.py`.
- The newer CRISPRi exploration flow uses files under `Crispri/`, especially `feature_engineering.py`, `MERF_crispri_with_visualizations.py`, `gnn_script.py`, `enhancedScripts/`, and `ensemble/`.
- The newer guide-design flow uses `crisprCAS9/tune_merf_with_feature.py` to train/tune a model bundle and `crisprCAS9/gRNA_design.py` to generate final candidate guides.

## 3. Repository Map

### Root Files

#### `README.md`

The root README currently contains only a minimal title. It does not document setup, dependencies, workflows, expected inputs, generated outputs, or canonical entrypoints.

#### `requirements.txt`

The requirements file lists many Python dependencies used by different experiments, including:

- `pandas`
- `numpy`
- `scipy`
- `matplotlib`
- `seaborn`
- `scikit-learn`
- `merf`
- `xgboost`
- `hyperopt`
- `shap`
- `tensorflow`
- `viennarna`
- `tqdm`
- `lightgbm`
- `torch`
- `biopython`
- `Bio`

This file is incomplete for the full repository because several scripts also depend on packages or binaries not fully captured here, including:

- `torch_geometric`
- `pytorch_lightning`
- `torchmetrics`
- `optuna`
- `gensim`
- `flaml`
- `statsmodels`
- RNA-FM / `fm`
- Bowtie command-line tools
- ViennaRNA command-line tools such as `RNAduplex` and `RNAfold`

`Bio` is likely not a correct PyPI dependency in the way it is listed; normally Biopython is installed via `biopython`.

#### `prj3.tldr`

This appears to be a short project note or summary artifact. It is not a full workflow document.

#### `gene_feature_map.tsv`

This is a key file for the newer guide-design pipeline. It maps genes to gene-level context features used during prediction. Observed columns include:

- `geneid`
- `gene_GC_content`
- `distance_operon`
- `distance_operon_perc`
- `operon_downstream_genes`
- `ess_gene_operon`
- `gene_length`
- `gene_expression_min`
- `gene_expression_max`

Observed size: about 4,430 gene rows and 9 columns.

### `0_Datasets/`

This is the main raw and curated data directory for the original CRISPRi modeling pipeline.

Important observed files:

- `E75_Rousset.csv`
- `E18_Cui.csv`
- `Wang_dataset.csv`
- `Expression_level_TPM.csv`
- `OperonSet.txt`
- `NC_000913.3.fasta`
- `NC_000913.3.gff3`
- `feature_engineering.py`
- Additional processed or derived CSV files depending on the run state.

The three main CRISPRi datasets have a shared broad schema and are tab-separated despite the `.csv` extension in at least some cases.

Observed dataset sizes:

| File | Approx rows | Approx columns | Notes |
| --- | ---: | ---: | --- |
| `E75_Rousset.csv` | 59,246 | 36 | Rousset dataset |
| `E18_Cui.csv` | 59,246 | 36 | Cui dataset |
| `Wang_dataset.csv` | 52,104 | 36 | Wang dataset |
| `Expression_level_TPM.csv` | 4,316 | 12 | Gene expression and gene length table |

Across the combined newer CRISPRi processed dataset, the repository reports:

- 170,596 total samples.
- 46 to 51 feature columns depending on processing stage.
- 4,430 unique genes.
- Dataset composition: roughly 34.7 percent Rousset, 34.7 percent Cui, 30.5 percent Wang.
- Target `log2FC` mean around -0.920.
- Target `log2FC` standard deviation around 1.688.
- Target range around -12.029 to 2.445.

Common biological and guide-level columns across processed CRISPRi datasets include:

- `seq` or sequence column equivalent.
- `geneid`
- `genename`
- `gene_biotype`
- `gene_essentiality`
- `log2FC`
- `guideid`
- `coding_strand`
- `gene_length`
- `gene_GC_content`
- `guide_GC_content`
- `distance_operon`
- `distance_operon_perc`
- `operon_downstream_genes`
- `ess_gene_operon`
- `if_promoter`
- `gene_expression_min`
- `gene_expression_max`
- thermodynamic features such as `MFE_hybrid_full`, `MFE_hybrid_seed`, `MFE_homodimer_guide`, `MFE_monomer_guide`
- `homopolymers`

### `Step1/`

This directory contains the original feature engineering scripts and notebooks.

#### `Step1/features.py`

This is one of the main original feature engineering entrypoints.

It:

- Accepts a training dataset with guide sequence and gene identifiers.
- Loads genome and annotation context from `0_Datasets/`.
- Computes gene metadata from the GFF annotation.
- Computes guide GC content.
- Computes gene GC content.
- Computes operon-position features.
- Computes promoter-proximity features.
- Computes gene expression min/max features from expression timepoint columns.
- Computes thermodynamic MFE features using ViennaRNA command-line tools.
- Computes homopolymer indicators.
- Writes an enriched feature table.

Important dependencies and assumptions:

- Expects input columns such as `seq` and `geneid`.
- Uses the E. coli reference genome file `NC_000913.3.fasta`.
- Uses the E. coli annotation file `NC_000913.3.gff3`.
- Uses `OperonSet.txt`.
- Uses `Expression_level_TPM.csv`.
- Has a hard-coded essential gene list for Keio/CRISPRi filtering.
- Calls external ViennaRNA binaries through subprocess.
- Removes temporary files through shell commands.

#### `Step1/feature_engineering.ipynb`

Notebook version of the feature engineering exploration. It mirrors or prototypes pieces of the script workflow.

#### `Step1/learningDataset.ipynb`

Exploratory notebook that previews the datasets, reference genome, GFF annotation, and operon file.

### `3_Segregating_gene_effects/`

This directory contains the original modeling logic for separating guide effects from gene effects.

#### `3_Segregating_gene_effects/median_subtracting_model.py`

This script trains guide-efficiency models after subtracting gene-level median effects.

Core idea:

- For each dataset and gene, compute the median `log2FC`.
- Define a guide activity score as gene median minus guide `log2FC`.
- Train models to predict this guide-specific activity rather than raw gene-dependent phenotype.

Important behavior:

- Loads the three main datasets from `0_Datasets/`.
- Filters to essential genes.
- Removes intergenic guides.
- Keeps coding-strand guides.
- Supports model choices including random forest, lasso, and Pasteur-style features.
- Supports cross-validation by guide or gene grouping depending on configuration.
- Saves trained models, feature headers, plots, SHAP outputs, and fold predictions.

Important outputs:

- `CRISPRi_model.sav`
- `CRISPRi_headers.sav`
- per-fold saved models
- evaluation plots
- `iteration_predictions.csv`

#### `3_Segregating_gene_effects/MERF_crispri.py`

This is a central original MERF implementation for CRISPRi.

MERF means Mixed Effects Random Forest. The script combines:

- Fixed effects: guide-level and sequence-level predictors.
- Random effects: gene-level and dataset-level structure.

Typical guide or fixed-effect features:

- sequence one-hot encodings
- guide GC content
- thermodynamic MFE values
- homopolymer flags
- promoter or operon position features
- optional Pasteur features

Typical gene or random-effect features:

- intercept
- dataset indicators
- `gene_GC_content`
- `distance_operon`
- `distance_operon_perc`
- `operon_downstream_genes`
- `ess_gene_operon`
- `gene_length`
- `gene_expression_min`
- `gene_expression_max`
- optional CAI

Important behavior:

- Filters essential, non-intergenic, coding-strand guides.
- Requires genes to have enough guides, commonly at least 5.
- Can run hyperparameter optimization.
- Splits by gene to better estimate generalization to unseen genes.
- Saves both the full MERF model and fixed-effect random forest model.
- Produces random-effect estimates and distance-dependence plots.

Important outputs:

- `Merf_model.sav`
- `CRISPRi_model.sav`
- `CRISPRi_headers.sav`
- random coefficient/effect files
- plots
- SHAP outputs
- `iteration_predictions.csv`

### `4_Deeplearning/`

This directory contains older deep-learning experiments.

#### `4_Deeplearning/median_subtracting_model_DL.py`

This script mirrors the median-subtraction setup but trains neural-network models.

Core behavior:

- Loads the three CRISPRi datasets.
- Applies essential/non-intergenic/coding-strand filters.
- Computes gene-level median-subtracted guide activity.
- Encodes guide sequence as a 4-channel tensor.
- Uses tabular features alongside sequence features.
- Performs cross-validation.
- Saves Lightning checkpoints, scalers, headers, predictions, and evaluation plots.

#### `4_Deeplearning/crispri_dl/architectures.py`

Defines deep-learning architectures, including:

- `Crispr1DCNN`
- `CrisprGRU`
- `CrisprOn1DCNN`

These models combine sequence encoders with tabular guide/gene features.

#### `4_Deeplearning/crispri_dl/dataloader.py`

Defines dataset/data-loader behavior for sequence tensors, tabular feature tensors, and targets.

#### `4_Deeplearning/crispri_dl/preprocessing.py`

Contains preprocessing helpers for:

- filtering
- sequence extraction
- one-hot encoding
- k-mer features
- gene-effect transformations

#### `4_Deeplearning/crispri_dl/shallow_models.py`

Includes traditional ML baselines such as linear models, lasso, elastic net, random forest, and gradient boosting with grouped cross-validation.

#### `4_Deeplearning/crispri_dl/deep_models.py`

Includes nested grouped cross-validation and Lightning training loops for CNN/GRU models.

Important issue:

- Some files import from `src.*`, but the package path in this repository appears to be `crispri_dl.*`. Unless the caller adjusts `PYTHONPATH` or has another package named `src`, those imports are likely broken.

### `5_gRNA_design/`

This directory contains the older CRISPRi guide-design pipeline.

#### `5_gRNA_design/CRISPRi_design_MERF.py`

This script designs CRISPRi guides from a genome FASTA and optional GFF annotation, then scores them with a saved model.

Core behavior:

- Accepts FASTA input.
- Optionally accepts GFF annotation and a target-gene list.
- Searches for PAM-compatible sites.
- Computes guide positions relative to genes.
- Computes GC content and promoter-related features.
- Computes thermodynamic features using ViennaRNA tools.
- Builds one-hot guide sequence features.
- Loads saved CRISPRi model and header artifacts.
- Predicts guide scores.
- Writes `gRNAs.csv`.
- Optionally computes SHAP explanations.

Important artifacts:

- `5_gRNA_design/saved_model/CRISPRi_headers.sav`
- `5_gRNA_design/saved_model/CRISPRi_model.sav`

Important issues:

- The script contains typo-level bugs such as `sys.exist()` and `.stripe()` in some paths.
- It assumes external ViennaRNA tools are available.
- It is tied to the older saved-model format.

#### `5_gRNA_design/environment.yml`

An older conda environment file. It pins older versions such as Python 3.8, older pandas, older scikit-learn, older SHAP, and older Biopython.

This environment may not match the newer `requirements.txt` or current model scripts.

### `Crispri/`

This directory appears to be a newer CRISPRi research branch. It is currently untracked according to the observed Git status, but it contains substantial project work.

Important files and subdirectories include:

- `feature_engineering.py`
- `features_dataset.csv`
- `data_summary.txt`
- `merf_results.txt`
- `MERF_crispri_with_visualizations.py`
- `merf_cripsri_off_targetting.py`
- `gnn_script.py`
- `fic_scheduler.py`
- `bowtie_approach/`
- `enhancedScripts/`
- `ensemble/`

#### `Crispri/feature_engineering.py`

This is a newer, lighter feature-engineering script.

It:

- Reads `cleaned_dataset.csv`.
- Computes standardized guide GC content.
- Computes a melting-temperature proxy.
- Normalizes or summarizes `log2FC`.
- Computes sequence length and nucleotide composition.
- Computes distance-related features.
- Computes `PAM_type`.
- Writes `features_dataset.csv`.
- Writes `feature_statistics.txt`.
- Writes `feature_distributions.png`.

This script is not equivalent to the original `Step1/features.py`. It is simpler and does not appear to reproduce all ViennaRNA-heavy thermodynamic features from the older pipeline.

#### `Crispri/features_dataset.csv`

Observed processed dataset:

- About 170,596 rows.
- About 51 columns.
- Combines Rousset, Cui, and Wang datasets.
- Includes guide, gene, sequence, target, and engineered features.

#### `Crispri/data_summary.txt`

Reports dataset-level summary information. Important observed values:

- 170,596 total samples.
- 4,430 unique genes.
- Rousset: about 34.7 percent.
- Cui: about 34.7 percent.
- Wang: about 30.5 percent.
- `log2FC` mean around -0.920.
- `log2FC` standard deviation around 1.688.

#### `Crispri/MERF_crispri_with_visualizations.py`

This extends the original MERF workflow with additional visualization and diagnostics.

Adds plots such as:

- learning curves
- residual diagnostics
- feature ablation
- cross-dataset heatmaps
- sequence-similarity histograms
- prediction-vs-observed plots

It keeps the same broad modeling idea:

- guide features as fixed effects
- gene/dataset features as random effects
- gene-level cross-validation

#### `Crispri/merf_results.txt`

Observed baseline MERF result summary. The reported baseline performance is weak in this result artifact:

- Mean R^2 around -0.1267.
- Mean Spearman around 0.0189.
- Mean Pearson around 0.0161.

This likely belongs to one specific baseline run and should not be interpreted as the best result across all experiments.

#### `Crispri/merf_cripsri_off_targetting.py`

This is a MERF script augmented with brute-force off-target feature computation.

It:

- Defines Hamming distance helpers.
- Computes reverse complements.
- Slides each guide across the genome and reverse complement.
- Counts off-targets with 0, 1, and 2 mismatches.
- Computes minimum off-target edit distance.
- Computes whether a guide is unique.
- Computes a weighted off-target score.

Important issue:

- This brute-force approach is computationally expensive.
- The CDS-region integration appears incomplete in this version because CDS regions may be empty or placeholder-derived, making `offtarget_in_CDS_count` unreliable.

#### `Crispri/bowtie_approach/`

This is the better off-target-scoring direction.

##### `Crispri/bowtie_approach/bowtie_offtargeting.py`

Uses Bowtie to find off-target alignments efficiently.

Core behavior:

- Builds a Bowtie genome index if missing.
- Writes guide sequences to FASTA.
- Runs Bowtie for mismatch levels 0, 1, and 2.
- Parses alignments.
- Excludes likely on-target alignments using target-position overlap.
- Computes:
  - `offtarget_count_m0`
  - `offtarget_count_m1`
  - `offtarget_count_m2`
  - `offtarget_in_CDS_count`
  - `min_offtarget_edit_distance`
  - `is_unique_guide`
  - `weighted_offtarget_score`

Requires external Bowtie binaries:

- `bowtie`
- `bowtie-build`

##### `Crispri/bowtie_approach/visual.py`

Creates visual summaries for off-target distributions:

- histogram plots
- cumulative count plots
- weighted score plots
- mismatch-level violin plots

#### `Crispri/gnn_script.py`

This is a graph neural network experiment for CRISPRi guide prediction.

Core idea:

- Convert guide RNA sequence and predicted RNA secondary structure into a graph.
- Use graph neural network layers to encode the guide.
- Combine graph embeddings with thermodynamic and gene-level features.
- Predict `log2FC`.

Key components:

- RNA secondary structure prediction using ViennaRNA where available.
- Fallback structure/MFE calculation if ViennaRNA is unavailable.
- Node features:
  - nucleotide one-hot encoding
  - position
  - sinusoidal position encodings
  - paired/unpaired flag
  - pair probability-like attributes
- Edge types:
  - backbone edges
  - base-pair edges
- Model families:
  - GAT
  - GCN
  - GraphSAGE
- Pooling:
  - global mean pooling
  - global max pooling
- Fusion:
  - graph encoder
  - thermodynamic encoder
  - gene-feature encoder

Important issue:

- The cross-validation helper appears to compute folds using `min(5, len(unique_genes)//10)` in at least one path, which may ignore a user-specified fold count.

#### `Crispri/enhancedScripts/`

This directory contains enhanced CRISPRi modeling experiments.

##### `Crispri/enhancedScripts/crispri_merf_predictor.py`

Enhanced MERF-like prediction workflow.

Adds:

- richer biological sequence features
- seed-region features
- PAM-proximal features
- 5-prime and 3-prime composition features
- dinucleotide frequencies
- GC-gradient features
- homopolymer features
- entropy features
- optional Word2Vec sequence embeddings
- optional LightGBM
- optional Optuna tuning
- optional SHAP interpretation
- stacked ensemble regression

Observed result artifact:

- `Crispri/enhancedScripts/results_merf_optimized/summary.txt`
- 7,400 filtered samples.
- 301 genes.
- 10-fold stacked ensemble.
- Overall Spearman around 0.1654.
- Overall R^2 around -0.0420.
- Gene-level Spearman around 0.1114.

##### `Crispri/enhancedScripts/crispri_gnn_predictor.py`

Enhanced model using RNA-FM-style embeddings.

Despite the file name, this version behaves more like an embedding-fusion neural model than a full graph-edge model.

Core behavior:

- Loads or attempts to load RNA-FM model through `fm`.
- Falls back to a 3-mer 640-dimensional vector representation if RNA-FM is unavailable.
- Projects RNA-FM embeddings.
- Encodes guide features.
- Encodes gene features.
- Uses attention and MLP fusion.
- Predicts `log2FC`.

Important dependencies:

- PyTorch
- optional RNA-FM / `fm`
- scikit-learn
- pandas/numpy/scipy

Observed log artifact:

- `Crispri/enhancedScripts/results_larger_model/larger_model(RNA-FM)log.txt`
- 7,400 samples.
- 301 genes.
- 5 folds.
- RNA-FM loaded on CPU in the observed log.
- Several folds show Spearman values between roughly 0.20 and 0.43, depending on fold.

#### `Crispri/ensemble/`

This directory contains stacked/ensemble CRISPRi prediction experiments.

Important files:

- `ensemble_crispri.py`
- `crispri_ensemble2.py`
- `script3.py`
- `script4.py`

##### `Crispri/ensemble/script4.py`

This appears to be the latest or most heavily developed ensemble script.

Core behavior:

- Loads and processes the CRISPRi datasets.
- Filters essential/non-intergenic/coding-strand guides.
- Keeps genes with enough guides.
- Generates sequence one-hot features.
- Generates sequence-composition features.
- Generates dinucleotide features.
- Adds dataset dummy variables.
- Adds gene-level features.
- Adds guide-level thermodynamic and distance features.
- Trains several base models:
  - MERF-like model
  - XGBoost model
  - CNN model
- Combines them with an ensemble/meta-model:
  - Ridge
  - Lasso
  - averaging
- Performs cross-validation by gene.
- Saves fold models, prediction plots, training predictions, test predictions, feature importance, and summary files.

The script includes regularization and safeguards compared with earlier ensemble attempts.

#### `Crispri/fic_scheduler.py`

This is a helper script that rewrites `gnn_script.py` to remove `verbose=True` from scheduler calls.

Important warning:

- This is source-mutating utility code and should not be part of normal model execution.
- It should not be run casually because it edits another source file.

### `crisprCAS9/`

This directory contains a newer model-tuning and guide-design pipeline.

The name suggests Cas9, but the repository context is CRISPRi guide-efficiency modeling. The scripts here are important because they appear connected to the generated `final_guide_predictions/` outputs.

#### `crisprCAS9/tune_merf_with_feature.py`

This script trains or tunes a MERF-like feature model and saves a model bundle.

Core behavior:

- Loads multiple datasets.
- Maps sequence and target columns into a standard format.
- Uses `log2FC` if available.
- Normalizes efficiency to 0 to 1 when values are outside that range.
- Builds features from:
  - one-hot encoded guide sequence
  - gene-level context features
- Uses a custom in-file sklearn-compatible MERF-like wrapper.
- Wraps the model in a scikit-learn pipeline with `StandardScaler`.
- Uses `GridSearchCV`.
- Groups observations by dataset for evaluation in the observed implementation.
- Saves the best model bundle.

Context features listed in the script:

- `gene_GC_content`
- `distance_operon`
- `distance_operon_perc`
- `operon_downstream_genes`
- `ess_gene_operon`
- `gene_length`
- `gene_expression_min`
- `gene_expression_max`
- `CAI`

Important saved artifacts:

- `merf_feature_tuning_run/final_best_merf_bundle_with_features/estimator_pipeline.joblib`
- `merf_feature_tuning_run/final_best_merf_bundle_with_features/headers.json`
- `merf_feature_tuning_run/final_best_merf_bundle_with_features/metadata.json`

Observed tuning result:

- Best CV R^2 around 0.5461.
- Best parameters included:
  - `model__max_features=sqrt`
  - `model__min_samples_leaf=2`
  - `model__n_estimators=100`
- Runtime around 693.72 minutes in the log.

Important issue:

- The script contains hard-coded absolute paths from a local machine. Those paths include inconsistent directory names compared with the current repository path.

#### `crisprCAS9/gRNA_design.py`

This is the newer final guide-design and prediction script.

Core behavior:

- Requires a genome FASTA.
- Requires a GFF annotation.
- Requires a saved model bundle.
- Requires a gene feature map.
- Searches candidate guides around genes.
- Supports PAM pattern matching, observed default `NGG`.
- Filters candidates by guide length and GC bounds.
- Builds prediction features:
  - 20 nt guide one-hot features, yielding 80 sequence features.
  - gene context features, yielding 8 context features in the observed final prediction setup.
- Loads the model bundle.
- Scores each guide.
- Filters by minimum efficiency score.
- Selects top N guides per gene.
- Writes CSV, FASTA, report, and plots.

Observed final run configuration from logs:

- FASTA: `crisprCas9/NC_000913.3.fasta`
- GFF: `crisprCas9/NC_000913.3.gff3`
- Model: `merf_feature_tuning_run/final_best_merf_bundle_with_features`
- Gene features: `gene_feature_map.tsv`
- Guide length: 20
- PAM: `NGG`
- Top guides per gene: 3
- Minimum score: 0.4
- Maximum GC: 85
- Minimum GC: 30
- SHAP: disabled
- Runtime: about 43.88 seconds

Important generated output:

- `final_guide_predictions/grna_predictions.csv`
- `final_guide_predictions/grna_report.txt`
- `final_guide_predictions/grna_sequences.fasta`
- plots and logs in `final_guide_predictions/`

Important issues:

- One error path references `candidates` outside the scope where it is defined.
- Pipeline prediction with `groups` may need careful parameter routing depending on the scikit-learn version.
- The help text says gene features should contain `gene_id`, but the observed file uses `geneid` as the index.

#### `crisprCAS9/older/`

This contains older Cas9/MERF model comparison experiments.

One observed log indicates:

- Models compared included RF, XGB, CNN, LSTM, GRU, and MERF.
- MERF was selected in at least one result.
- Average RMSE around 0.1118.
- Average R^2 around 0.3636.
- Average Pearson around 0.6079.
- Average Spearman around 0.7517.
- Runtime around 161 minutes.

This appears to be on a normalized efficiency setup and should not be directly compared to raw CRISPRi `log2FC` experiments.

### `Data_fusion/`

This directory contains notebooks and results for data-fusion experiments.

Important notebooks:

- `data_fusion.ipynb`
- `datafusionCheck.ipynb`

These explore combining datasets and training/evaluating models across fused data. They use libraries such as scikit-learn and FLAML in some paths.

Generated results appear in subdirectories such as:

- `results_E18/`

### `Feature Engineering/`

This directory contains feature-set exploration notebooks and outputs.

Important notebooks:

- `feature_set.ipynb`
- `FLAML.ipynb`

Observed themes:

- Preprocessing and feature-set experiments.
- Model evaluation.
- SHAP or feature importance analysis.
- FLAML AutoML experiments for `log2FC` prediction.

### `EDA/`

This directory contains exploratory analysis.

#### `EDA/eda.ipynb`

Observed notebook themes:

- Quick dataset exploration.
- Efficiency/log2FC distribution plots.
- Basic regression and mixed-model exploration.
- Early investigation of gene and guide effects.

### `final_guide_predictions/`

This is a generated-output directory for the newer guide-design pipeline.

Important files:

- `grna_predictions.csv`
- `grna_report.txt`
- `grna_sequences.fasta`
- `log.txt`
- plots and additional output artifacts depending on run settings

Observed `grna_predictions.csv`:

- About 26,278 selected guide rows.
- About 23 columns.
- Generated by the newer `crisprCAS9/gRNA_design.py` pipeline.

Observed `grna_report.txt`:

- Generated on 2025-09-08 at 18:41:35.
- Model bundle: `merf_feature_tuning_run/final_best_merf_bundle_with_features`.
- Total gRNAs selected: 26,278.

Observed `log.txt`:

- Shows the final command/run arguments.
- Confirms guide length, PAM, score threshold, GC limits, model path, and runtime.

### `merf_feature_tuning_run/`

This is a generated training/tuning artifact directory.

Important files and subdirectories:

- `log_tuning.txt`
- `final_best_merf_bundle_with_features/`

Observed `log_tuning.txt`:

- Run completed on 2025-09-08.
- Best CV R^2 around 0.5461.
- Best parameters:
  - `model__max_features=sqrt`
  - `model__min_samples_leaf=2`
  - `model__n_estimators=100`
- Runtime around 693.72 minutes.

The model bundle is consumed by `crisprCAS9/gRNA_design.py`.

### `results_enhanced/`

This appears to be an output directory from enhanced modeling runs.

Observed log themes:

- Enhanced MERF-like experiments.
- Around 7,400 filtered guides.
- Over 100 guide features in at least one run.
- Around 11 gene features in at least one run.
- Spearman values around 0.18 to 0.30 in some folds.
- R^2 values around 0.02 to 0.08 in some folds.

This directory is generated output, not source code.

### `crispr/`

This appears to be a local Python virtual environment included inside the repository tree.

Important warning:

- A virtual environment should normally not be versioned with project source.
- It makes repository search noisy.
- It can hide dependency problems because the environment state is local and not reproducible from the source files alone.

## 4. Dataset Inventory And Target Variables

### Main Training Datasets

The main CRISPRi training data comes from:

- `0_Datasets/E75_Rousset.csv`
- `0_Datasets/E18_Cui.csv`
- `0_Datasets/Wang_dataset.csv`

These datasets are used repeatedly across:

- original feature engineering
- median-subtraction models
- MERF models
- deep-learning models
- newer CRISPRi experiments
- ensemble experiments

The central target is usually `log2FC`.

Interpretation:

- More negative `log2FC` generally means stronger knockdown or stronger phenotype.
- Some scripts transform this into a guide activity score.
- Some newer scripts normalize the target into a 0 to 1 efficiency scale.

### Gene-Level Context Data

Gene-level context comes from:

- GFF annotation.
- FASTA genome.
- operon file.
- expression table.
- derived `gene_feature_map.tsv`.

Gene context is critical because raw guide outcome is heavily affected by the target gene. Models in this repo repeatedly try to separate:

- guide-intrinsic activity
- gene-specific effect
- dataset-specific effect

### Important Target Transformations

#### Raw `log2FC`

Used by many exploratory, MERF, GNN, enhanced, and ensemble models.

#### Median-Subtracted Activity

Used by older median-subtraction pipelines.

Formula concept:

```text
activity_score = median_log2FC_for_gene_in_dataset - guide_log2FC
```

This attempts to remove gene-level phenotype strength and train on guide-specific activity.

#### Normalized Efficiency

Used in some `crisprCAS9/` workflows. If target values are outside 0 to 1, the script normalizes them. This makes results not directly comparable to raw `log2FC` models.

## 5. Feature Engineering Details

The repository uses several feature categories.

### Sequence Features

Common sequence-derived features:

- one-hot encoded guide sequence
- nucleotide content
- GC content
- A/T/G/C fractions
- dinucleotide frequencies
- k-mer features in some enhanced scripts
- seed-region composition
- PAM-proximal composition
- 5-prime and 3-prime composition
- sequence entropy
- homopolymer indicators

### Thermodynamic Features

Older and some newer workflows use ViennaRNA-style features:

- `MFE_hybrid_full`
- `MFE_hybrid_seed`
- `MFE_homodimer_guide`
- `MFE_monomer_guide`

These require external ViennaRNA tools, not just the Python `viennarna` package in all cases.

Observed command-line tool references include:

- `RNAduplex`
- versioned names such as `RNAduplex2.4.14`
- `RNAfold`
- versioned names such as `RNAfold2.4.14`

### Gene Features

Common gene features:

- `gene_GC_content`
- `gene_length`
- `gene_expression_min`
- `gene_expression_max`
- `distance_operon`
- `distance_operon_perc`
- `operon_downstream_genes`
- `ess_gene_operon`
- optional CAI

### Operon And Promoter Features

The original feature engineering uses `OperonSet.txt` to derive:

- distance of the guide target within the operon
- relative distance within operon
- number of downstream genes in the operon
- whether downstream essential genes exist
- whether a guide is near promoter-relevant regions

### Dataset Features

Some models include dataset indicators because Rousset, Cui, and Wang data can have different distributions and experimental conditions.

### Off-Target Features

Off-target workflows compute:

- number of exact off-target hits
- number of one-mismatch off-target hits
- number of two-mismatch off-target hits
- number of off-targets in CDS regions
- minimum off-target edit distance
- uniqueness flag
- weighted off-target score

The Bowtie workflow is the more scalable implementation.

## 6. Modeling Approaches

### Median-Subtracted Classical Models

Purpose:

- Remove gene-level median effects.
- Train a model on guide-specific activity.

Models:

- random forest
- lasso
- Pasteur-style model/features

Strength:

- Better biological framing than naive raw `log2FC` prediction.

Weakness:

- Requires enough guides per gene.
- Can be sensitive to dataset-specific distributions.

### MERF Models

Purpose:

- Model fixed guide effects and random gene/dataset effects jointly.

Fixed effects:

- guide sequence
- guide composition
- thermodynamic guide features
- distance and promoter features

Random effects:

- gene identity
- dataset identity
- gene-level biological features

Strength:

- Good conceptual fit for guide screens where gene identity strongly affects observed phenotype.

Weakness:

- The implementation is complex.
- Several versions exist.
- Performance varies significantly across scripts and preprocessing choices.

### Deep-Learning Models

Purpose:

- Learn sequence patterns directly from guide sequence tensors plus tabular features.

Architectures:

- 1D CNN
- GRU
- CRISPRon-style CNN

Strength:

- Can learn sequence motifs without manually specifying all features.

Weakness:

- Requires careful grouped validation.
- More dependencies.
- Older package imports may be broken.

### GNN Models

Purpose:

- Represent guide RNA sequence and secondary structure as a graph.

Strength:

- More biologically expressive representation of RNA structure.

Weakness:

- Requires PyTorch Geometric.
- Requires or benefits from ViennaRNA.
- More complex and harder to reproduce.

### RNA-FM / Embedding Models

Purpose:

- Use pretrained RNA language-model embeddings or fallback k-mer embeddings.

Strength:

- Can leverage pretrained sequence representations.

Weakness:

- RNA-FM dependency may not be installed.
- CPU inference can be slow.
- Not a clean graph model despite some naming.

### Ensemble Models

Purpose:

- Combine complementary model families.

Base models:

- MERF
- XGBoost
- CNN

Meta-models:

- Ridge
- Lasso
- averaging

Strength:

- Can combine signal from hand-engineered, tree-based, and neural approaches.

Weakness:

- High complexity.
- Many generated artifacts.
- Easy to overfit unless validation is strictly gene-grouped.

## 7. Guide-Design Pipelines

### Older CRISPRi Guide Design

Entrypoint:

- `5_gRNA_design/CRISPRi_design_MERF.py`

Uses:

- older saved CRISPRi model artifacts
- ViennaRNA-derived thermodynamic features
- older header format

Best considered legacy unless fixed and validated.

### Newer Guide Design

Entrypoint:

- `crisprCAS9/gRNA_design.py`

Uses:

- genome FASTA
- GFF annotation
- `gene_feature_map.tsv`
- model bundle from `merf_feature_tuning_run/final_best_merf_bundle_with_features`

Outputs:

- ranked guide prediction CSV
- guide FASTA
- report
- plots
- logs

This appears to be the pipeline that generated the current `final_guide_predictions/` directory.

## 8. Generated Outputs And Artifacts

The repository contains many generated artifacts. Important categories:

### Model Artifacts

Examples:

- `.sav` models from older sklearn/MERF workflows.
- `.joblib` model bundles from newer workflows.
- PyTorch checkpoints from deep learning.
- scaler files.
- feature header files.
- metadata JSON files.

### Prediction Outputs

Examples:

- `iteration_predictions.csv`
- `grna_predictions.csv`
- train/test predictions from ensemble scripts.

### Reports And Logs

Examples:

- `grna_report.txt`
- `log.txt`
- `log_tuning.txt`
- `data_summary.txt`
- `merf_results.txt`
- enhanced model summaries.

### Plots

Examples:

- feature distributions
- predicted vs observed plots
- residual plots
- SHAP plots
- feature importance plots
- off-target distribution plots
- cross-validation summary plots

## 9. Dependencies And Environment Notes

### Python Dependencies

Common Python dependencies:

- pandas
- numpy
- scipy
- scikit-learn
- matplotlib
- seaborn
- Biopython
- merf
- xgboost
- lightgbm
- hyperopt
- optuna
- shap
- torch
- pytorch_lightning
- torchmetrics
- torch_geometric
- tensorflow
- gensim
- flaml
- statsmodels
- tqdm

Not every workflow needs every dependency.

### External Command-Line Tools

Some scripts require non-Python tools:

- ViennaRNA tools:
  - `RNAduplex`
  - `RNAfold`
- Bowtie:
  - `bowtie`
  - `bowtie-build`

These need to be installed separately and available on `PATH`.

### Environment Mismatch

There is both:

- `requirements.txt`
- `5_gRNA_design/environment.yml`

They are not equivalent. The conda environment is older and pinned; the requirements file is broader but incomplete for all workflows.

### Local Virtual Environment In Repo

The `crispr/` directory appears to be a local virtualenv. It should not be treated as source code.

## 10. Known Bugs, Risks, And Reproducibility Issues

### Minimal README

The root README does not explain how to run the project.

### No Single Canonical Entrypoint

There are many scripts that overlap. A new contributor cannot tell from README alone which pipeline is current.

### Hard-Coded Absolute Paths

Several scripts include absolute paths from a specific local machine. Some paths appear inconsistent with the current directory name, such as differences between `My Projects` and `MyProjects`.

This affects reproducibility.

### Generated Artifacts Mixed With Source

Model outputs, plots, logs, and prediction files are mixed with scripts. This makes it harder to distinguish source from results.

### Local Virtualenv Inside Repo

The `crispr/` virtualenv makes searches noisy and should normally be excluded from version control.

### Duplicate Scripts

There are duplicate or near-duplicate scripts across:

- `0_Datasets/`
- `Step1/`
- `Crispri/0_Datasets/`
- `3_Segregating_gene_effects/`
- `Crispri/`
- `Crispri/enhancedScripts/`
- `Crispri/ensemble/`

### Import Problems

Some deep-learning modules import from `src.*`, but the visible package directory is `crispri_dl`. These imports may fail without custom path setup.

### Script-Time Side Effects

Some scripts parse arguments, create output directories, prompt the user, or remove directories at import/runtime in ways that make them hard to reuse as libraries.

### Destructive Output Handling

Some older scripts ask whether to delete existing output directories and then run removal commands. This should be made safer and non-interactive for reproducible pipelines.

### Legacy Guide-Design Bugs

`5_gRNA_design/CRISPRi_design_MERF.py` contains likely typo bugs such as:

- `sys.exist()`
- `.stripe()`

These paths need fixing before relying on the legacy guide-design script.

### Newer Guide-Design Edge Cases

`crisprCAS9/gRNA_design.py` has possible issues:

- undefined `candidates` variable in one error path
- possible scikit-learn pipeline parameter-routing issue when passing `groups`
- mismatch between help text saying `gene_id` and observed gene-feature map using `geneid`

### Brute-Force Off-Target Scalability

The brute-force off-target script scans guides across the genome directly and can be very slow. The Bowtie-based workflow is more scalable.

### Incomplete CDS Off-Target Integration

The brute-force off-target script appears to have incomplete CDS-region handling, so CDS off-target counts may not be reliable there.

### Performance Comparisons Are Not Directly Comparable

Different scripts use different:

- filters
- targets
- target transformations
- train/test grouping strategies
- feature sets
- normalization strategies
- datasets

Therefore, reported R^2 or Spearman values from one directory should not be compared directly with another without checking the exact preprocessing and target definition.

## 11. Recommended Canonical Workflow

Based on the current repository state, the most practical canonical workflow should be:

1. Treat `0_Datasets/` as the raw source data directory.
2. Treat `gene_feature_map.tsv` as the gene-context input for final guide prediction.
3. Use `crisprCAS9/tune_merf_with_feature.py` to train or reproduce the current saved model bundle, after replacing hard-coded absolute paths with configurable arguments.
4. Use `crisprCAS9/gRNA_design.py` to generate new guide predictions from FASTA, GFF, model bundle, and gene features.
5. Treat `final_guide_predictions/` as generated output, not source.
6. Keep `Crispri/` as the active research/experimental area for CRISPRi modeling improvements.
7. Treat `5_gRNA_design/` as legacy until typo bugs and environment assumptions are fixed.
8. Treat `4_Deeplearning/` as legacy/experimental until import paths and dependencies are fixed.

Recommended future cleanup:

- Write a real root README.
- Add a single `configs/` directory for dataset/model paths.
- Remove hard-coded absolute paths.
- Move generated outputs under `outputs/`.
- Move saved models under `models/`.
- Add `.gitignore` entries for `.DS_Store`, virtualenvs, caches, checkpoints, and generated plots.
- Remove or archive the local `crispr/` virtualenv from the repo.
- Consolidate duplicate feature engineering code.
- Consolidate duplicate MERF scripts.
- Add small smoke-test datasets.
- Add reproducible command examples for:
  - feature generation
  - model training
  - guide prediction
  - off-target scoring
- Add dependency files per workflow or a fully tested environment file.

## 12. Suggested Documentation Status Labels

Because the repository contains both source and generated/experimental artifacts, it is useful to label areas as follows:

| Area | Suggested status |
| --- | --- |
| `0_Datasets/` | source data and reference inputs |
| `Step1/` | legacy feature engineering |
| `3_Segregating_gene_effects/` | legacy/core classical modeling |
| `4_Deeplearning/` | legacy/experimental deep learning |
| `5_gRNA_design/` | legacy guide design |
| `Crispri/` | newer active CRISPRi research branch |
| `crisprCAS9/` | newer model tuning and guide-design pipeline |
| `final_guide_predictions/` | generated prediction output |
| `merf_feature_tuning_run/` | generated model-training output |
| `results_enhanced/` | generated enhanced-model output |
| `crispr/` | local virtual environment, not source |

## 13. Practical Orientation For New Contributors

If the goal is to understand the repository:

1. Start with this file.
2. Inspect `0_Datasets/` to understand raw input columns.
3. Read `Step1/features.py` for the original feature engineering concept.
4. Read `3_Segregating_gene_effects/MERF_crispri.py` for the original MERF modeling logic.
5. Read `Crispri/MERF_crispri_with_visualizations.py` for the newer CRISPRi MERF variant.
6. Read `crisprCAS9/tune_merf_with_feature.py` for the model bundle training logic.
7. Read `crisprCAS9/gRNA_design.py` for the final guide-design and prediction workflow.
8. Inspect `final_guide_predictions/log.txt` and `grna_report.txt` to see how the final predictions were generated.

If the goal is to run the current final prediction pipeline:

1. Install Python dependencies for pandas, numpy, scipy, scikit-learn, joblib, Biopython, matplotlib, seaborn, and any model-specific packages needed by the saved bundle.
2. Confirm FASTA and GFF paths.
3. Confirm `gene_feature_map.tsv` is available.
4. Confirm the model bundle exists under `merf_feature_tuning_run/final_best_merf_bundle_with_features`.
5. Run `crisprCAS9/gRNA_design.py` with explicit arguments for all paths.

If the goal is to improve model quality:

1. Use gene-grouped cross-validation.
2. Keep target definition fixed before comparing models.
3. Compare raw `log2FC`, median-subtracted activity, and normalized efficiency separately.
4. Avoid comparing metrics across scripts unless preprocessing is identical.
5. Prefer Bowtie off-target features over brute-force off-target features for scalability.
6. Record exact dependency versions and command lines for each experiment.

## 14. Bottom Line

This repository contains a substantial CRISPRi guide-efficiency modeling effort, but it mixes multiple generations of research code and generated artifacts. The core scientific idea is consistent: guide performance depends on both guide-intrinsic sequence/thermodynamic properties and gene/dataset context. The central engineering challenge is reproducibility: the repository needs a clearer canonical pipeline, cleaned dependencies, path configuration, and separation between source code and generated outputs.

The most current practical path appears to be the `crisprCAS9/` model-bundle plus guide-design workflow that generated `final_guide_predictions/`, while the `Crispri/` directory contains the richest newer experimental modeling work.
