# Research Gap: CRISPRi Guide Efficiency and Specificity Prediction

## 1. Project Context

This project focuses on bacterial CRISPR interference (CRISPRi) guide RNA efficiency prediction, primarily for *Escherichia coli* K-12 MG1655. The repository contains several generations of work: dataset curation, feature engineering, MERF-based modeling, deep learning experiments, graph neural network variants, ensemble models, off-target analysis, and final guide-design outputs.

The project report, `PRJ4_SheenaMittal.pdf`, presents the work as **Guide-Net: A Hybrid Model for CRISPRi Target Specificity Analysis**. Its stated goal is to build a scalable, interpretable, and biologically informed CRISPRi guide-design framework that integrates guide sequence features, operon context, gene expression, thermodynamic properties, and off-target specificity.

The repository deep-dive in `REPO_DEEP_DIVE.md` shows that the codebase supports this broad direction but also exposes important unresolved limitations. These limitations define the main research gap and provide strong directions for future work.

## 2. Main Research Gap Statement

The central research gap is the lack of a **reproducible, experimentally validated, specificity-aware CRISPRi guide-design framework for bacteria that generalizes reliably across unseen genes, datasets, biological conditions, and bacterial species**.

Existing approaches, including the MERF-based and deep-learning variants explored in this repository, show that CRISPRi guide performance depends on more than guide sequence alone. Important predictors include gene-level effects, operon structure, expression level, guide position, GC content, thermodynamic stability, and off-target potential. However, the current state of the project still leaves several open research problems:

- Model performance is not consistently comparable across scripts because different target definitions and preprocessing choices are used.
- Off-target specificity is analyzed but not fully integrated into the final model objective.
- Final guide predictions are generated computationally but are not connected to an experimental validation feedback loop.
- Most modeling is limited to *E. coli* K-12 MG1655 and has not been proven to transfer across bacterial species or growth conditions.
- Deep learning, GNN, RNA-FM, and ensemble models are explored, but their generalization remains unstable under strict grouped validation.
- The repository has reproducibility issues that make it difficult to turn the research idea into a dependable scientific tool.

A concise research-gap formulation is:

> Although recent CRISPRi guide-design models integrate sequence, positional, thermodynamic, and gene-level features, there remains a major gap in developing a reproducible and experimentally validated framework that jointly optimizes guide efficiency and specificity while generalizing across unseen genes, datasets, growth conditions, and bacterial species.

## 3. Evidence From The Current Repository

The repository contains strong evidence that the problem has been explored from multiple angles, but it also shows that the research problem is not fully solved.

### 3.1 Multiple Model Families Have Been Attempted

The codebase includes:

- Classical median-subtraction models.
- MERF and mixed-effect random forest models.
- Random forest and XGBoost variants.
- Deep-learning models such as CNN and GRU.
- GNN models based on RNA secondary-structure graphs.
- RNA-FM or sequence-embedding-based models.
- Stacked ensemble models combining MERF, XGBoost, and CNN predictions.

This breadth shows that the project is not missing model experimentation. Instead, the gap lies in **stable, comparable, biologically valid, and reproducible model evaluation**.

### 3.2 Reported Performance Is Not Consistent Across Artifacts

The PRJ4 report presents MERF as the strongest method and reports high performance, including approximate values such as:

- MERF average R2 around 0.52.
- MERF mean Spearman correlation around 0.78.
- Deep learning R2 around 0.48.
- Deep learning Spearman around 0.75.
- Random-effect correlation with median gene-level logFC above 0.91.

However, the repository also contains result artifacts showing much weaker performance in some runs:

- `Crispri/merf_results.txt` reports a baseline MERF mean R2 around -0.1267 and mean Spearman around 0.0189.
- `Crispri/enhancedScripts/results_merf_optimized/summary.txt` reports an enhanced stacked ensemble with overall Spearman around 0.1654 and R2 around -0.0420.
- `merf_feature_tuning_run/log_tuning.txt` reports a stronger best CV R2 around 0.5461 for a tuned model bundle, but this appears to use a different target transformation and workflow.

These differences do not necessarily mean the report is wrong. They indicate that different scripts use different:

- data filters
- target variables
- target transformations
- validation strategies
- feature sets
- model versions
- grouping definitions
- output metrics

This creates a benchmarking gap: the project needs a single controlled evaluation framework where all models are compared under identical preprocessing, targets, and validation splits.

### 3.3 Target Definitions Are Not Unified

Different scripts predict or transform different outcomes:

- Raw `log2FC`.
- Median-subtracted guide activity.
- Normalized efficiency between 0 and 1.

These targets are related but not interchangeable. A model with strong performance on normalized efficiency cannot be directly compared with a model trained on raw `log2FC` or median-subtracted activity.

This creates a methodological gap: the project needs a clear definition of the final prediction target and a justification for why that target best supports experimental guide selection.

### 3.4 Off-Target Analysis Exists But Is Not Fully Integrated

The repository includes two off-target directions:

- A brute-force off-target scanning approach.
- A Bowtie-based off-target scoring approach.

The Bowtie-based approach is more scalable and computes useful features such as:

- exact off-target count
- one-mismatch off-target count
- two-mismatch off-target count
- CDS-region off-target count
- minimum off-target edit distance
- guide uniqueness
- weighted off-target score

However, off-target scoring appears mostly as an analysis or post-processing step. It is not clearly optimized jointly with guide efficiency in the main model training objective.

This creates a specificity-integration gap: guide ranking should consider both predicted repression efficiency and predicted specificity risk in a unified scoring framework.

### 3.5 Final Guide Predictions Are Not Experimentally Closed-Loop

The repository contains final guide predictions, including `final_guide_predictions/grna_predictions.csv`, generated from the newer guide-design pipeline. This demonstrates that the system can produce ranked candidate guides.

However, the repository does not show a closed-loop validation workflow where:

1. top predicted guides are experimentally tested,
2. measured repression values are collected,
3. model predictions are compared against new wet-lab outcomes,
4. errors are analyzed,
5. the new data are reintegrated into model training.

This creates an experimental validation gap. Without external validation, the guide-ranking pipeline remains computationally promising but not fully proven for practical wet-lab deployment.

### 3.6 Reproducibility Is A Major Practical Limitation

The repository contains:

- many duplicate or near-duplicate scripts,
- hard-coded absolute paths,
- mixed source and generated artifacts,
- inconsistent environment files,
- a local virtual environment in the repo tree,
- result folders mixed with source folders,
- older scripts with likely runtime bugs,
- incomplete dependency capture for some workflows.

These issues do not reduce the scientific value of the idea, but they make it difficult for another researcher to reproduce the same results reliably.

This creates a reproducibility gap: a strong research contribution should include a stable, documented, configurable, and repeatable pipeline.

## 4. Evidence From The PRJ4 Report

The PRJ4 report clearly identifies the motivation for this work:

- CRISPRi guide performance varies across genomic and regulatory contexts.
- Existing tools often focus too narrowly on sequence-level properties.
- Bacterial CRISPRi needs context-aware modeling because operons, gene expression, and positional effects matter.
- Gene-stratified validation is needed to avoid inflated performance from guide-level leakage.
- MERF is useful because it separates guide-level fixed effects from gene-level random effects.
- SHAP-based interpretation helps identify biological drivers of repression.
- Bowtie-based off-target analysis supports specificity-aware guide evaluation.

The report also points toward future needs:

- extension to additional bacterial species,
- richer biological context,
- improved graph or transformer models as more data become available,
- experimental feedback loops,
- packaging as a user-friendly tool,
- integration of CRISPRi efficiency prediction with mismatch-aware specificity scoring.

These points support the same main gap: current CRISPRi guide-design systems need stronger generalization, specificity integration, validation, and reproducibility.

## 5. Specific Research Gaps

### 5.1 Generalization Gap

The current project is mainly centered on *E. coli* K-12 MG1655. The model uses *E. coli*-specific datasets, genome annotation, operon structure, and expression information.

Open problem:

- It is not yet clear whether the model generalizes to other bacterial species, strains, growth conditions, or experimental settings.

Why this matters:

- Bacteria differ in GC content, operon architecture, regulatory networks, genome organization, and expression behavior.
- A model that performs well on *E. coli* may fail on species with different transcriptional structure.

Research opportunity:

- Develop and evaluate cross-species or domain-adaptive CRISPRi guide-efficiency models.
- Use leave-one-dataset-out and leave-one-condition-out validation.
- Add species-specific context features and evaluate transfer learning.

### 5.2 Specificity And Off-Target Integration Gap

The current pipeline can compute off-target features, especially through Bowtie. However, specificity is not fully integrated into model training or final guide ranking.

Open problem:

- The guide ranking objective mainly emphasizes predicted efficiency, while off-target risk is handled separately or after prediction.

Why this matters:

- A guide with high predicted repression may still be undesirable if it has high off-target risk.
- Practical guide design requires both high efficiency and high specificity.

Research opportunity:

- Build a multi-objective guide ranking score that combines:
  - predicted repression efficiency,
  - off-target burden,
  - mismatch severity,
  - CDS-region off-target risk,
  - guide uniqueness,
  - GC and sequence-quality filters.

### 5.3 Experimental Validation Gap

The repository generates final guide predictions, but there is no visible wet-lab validation loop.

Open problem:

- It is unknown how accurately the top-ranked guides perform in new experiments outside the training datasets.

Why this matters:

- Computational performance on historical datasets is not enough to prove practical guide-design utility.
- Experimental validation is necessary to confirm real-world repression efficiency and specificity.

Research opportunity:

- Select a panel of high-, medium-, and low-scoring guides.
- Experimentally test them across selected genes.
- Compare predicted and observed repression.
- Use failures to refine features, calibration, and ranking.

### 5.4 Benchmarking Gap

The repository contains many model variants, but they are not all compared in one controlled benchmark.

Open problem:

- Current result artifacts are difficult to compare because they use different preprocessing and evaluation choices.

Why this matters:

- Claims such as "MERF outperforms deep learning" are only rigorous if all models use the same data, target, feature set, and validation splits.

Research opportunity:

- Create a unified benchmark harness for:
  - MERF,
  - random forest,
  - XGBoost,
  - CNN,
  - GNN,
  - RNA-FM embedding models,
  - ensemble models.
- Evaluate all models under:
  - same training rows,
  - same test rows,
  - same target definition,
  - same gene-stratified folds,
  - same metrics.

### 5.5 Uncertainty And Calibration Gap

The current pipeline outputs predicted guide scores but does not clearly provide calibrated uncertainty estimates.

Open problem:

- A user cannot easily distinguish between a guide that is confidently high-scoring and a guide that is high-scoring but uncertain.

Why this matters:

- Wet-lab validation is expensive.
- Researchers need confidence-aware rankings to choose guides for experiments.

Research opportunity:

- Add uncertainty estimates using:
  - bootstrap ensembles,
  - quantile regression,
  - conformal prediction,
  - Bayesian-style random effects,
  - prediction intervals.
- Rank guides by both expected efficiency and prediction confidence.

### 5.6 Biological Context Gap

The project includes important biological features such as expression, operon context, GC content, thermodynamics, and guide position. However, richer biological context is still missing.

Open problem:

- The model does not fully capture condition-specific regulation, regulatory networks, chromosomal structure, or dynamic transcriptional states.

Why this matters:

- CRISPRi repression depends on biological state.
- A guide may behave differently under different growth media, stress conditions, or expression regimes.

Research opportunity:

- Add context such as:
  - condition-specific RNA-seq,
  - promoter strength,
  - transcription factor regulation,
  - chromosomal accessibility proxies,
  - operon confidence scores,
  - essentiality under condition-specific screens,
  - regulatory network centrality.

### 5.7 Reproducibility Gap

The repository demonstrates strong experimentation but lacks a clean, reproducible research package.

Open problem:

- Reproducing the reported results is difficult because the workflow is spread across many scripts and generated artifacts.

Why this matters:

- Reproducibility is essential for scientific credibility.
- A guide-design tool must be easy for other researchers to install, run, and validate.

Research opportunity:

- Build a canonical, configurable pipeline with:
  - one training entrypoint,
  - one prediction entrypoint,
  - versioned configs,
  - locked dependencies,
  - documented commands,
  - fixed benchmark splits,
  - automated smoke tests,
  - clear separation of source, data, models, and outputs.

## 6. Best Proposed Research Direction

The strongest future research direction is:

> Develop a calibrated, multi-objective bacterial CRISPRi guide-ranking framework that jointly predicts repression efficiency and off-target specificity, evaluates generalization under strict gene-stratified and cross-dataset validation, and supports experimental feedback for continuous model improvement.

This direction is strong because it directly builds on the existing project while addressing its most important open limitations.

It would combine:

- MERF or another hierarchical model for gene-level effects.
- Bowtie-based off-target features for specificity.
- Unified target definition and benchmark splits.
- Calibration or uncertainty estimation.
- SHAP or feature-attribution analysis for interpretability.
- Experimental validation of top-ranked guides.
- A reproducible software pipeline.

## 7. Polished Report-Ready Research Gap Paragraph

The key research gap addressed by this work is the lack of a reproducible, interpretable, and specificity-aware CRISPRi guide-design framework for bacteria that can generalize beyond dataset-specific and gene-specific patterns. While existing models have shown that sequence, positional, thermodynamic, and gene-level features influence CRISPRi repression, current approaches remain limited by inconsistent validation strategies, weak cross-context generalization, limited integration of off-target risk, and absence of experimental feedback. This creates the need for a unified model that separates guide-level and gene-level effects, ranks guides using both efficiency and specificity, and provides interpretable, uncertainty-aware predictions for practical bacterial CRISPRi design.

## 8. Possible Thesis Or Project Objectives Derived From The Gap

Based on the identified research gap, the project can be framed around the following objectives:

1. Develop a unified CRISPRi guide-efficiency prediction pipeline that integrates sequence, thermodynamic, positional, operon, expression, and off-target features.
2. Establish a controlled benchmarking framework for comparing MERF, tree-based models, deep-learning models, GNNs, RNA-FM embeddings, and ensemble methods under identical validation conditions.
3. Design a multi-objective guide-ranking score that combines predicted repression efficiency with off-target specificity.
4. Add uncertainty-aware prediction so that guide rankings reflect both expected performance and confidence.
5. Evaluate model generalization using gene-stratified, dataset-stratified, and cross-condition validation.
6. Interpret model predictions using SHAP or related methods to identify biologically meaningful determinants of CRISPRi repression.
7. Package the final workflow into a reproducible, configurable tool for bacterial CRISPRi guide design.

## 9. Suggested Future Work

The following future work would strengthen the research contribution:

- Standardize all model comparisons around a single target definition.
- Create fixed gene-stratified benchmark splits and reuse them across all model families.
- Add leave-one-dataset-out validation to test robustness across experimental sources.
- Integrate Bowtie-derived off-target features directly into guide ranking.
- Add calibrated confidence intervals for predictions.
- Validate selected guide predictions experimentally.
- Extend the framework beyond *E. coli* to at least one additional bacterial species.
- Improve the GNN/RNA-FM direction only after establishing a larger and cleaner training dataset.
- Convert the repository into a reproducible package with stable commands and documented dependencies.
- Create a small example dataset so the full pipeline can be tested quickly.

## 10. Final Summary

The project already addresses an important biological and computational problem: CRISPRi guide efficiency depends on complex interactions between guide sequence, gene context, operon structure, thermodynamics, expression, and specificity. The strongest current contribution is the use of mixed-effect modeling to separate guide-level effects from gene-level effects.

The remaining research gap is not simply "build another model." The real gap is to build a **validated, specificity-aware, uncertainty-aware, and reproducible bacterial CRISPRi guide-design framework** that performs reliably outside the exact datasets and conditions used for training.

This gap is scientifically meaningful, technically feasible, and directly supported by both the project report and the repository evidence.
