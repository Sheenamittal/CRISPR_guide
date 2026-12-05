# Paper-First Action Plan

Last updated: May 2026

## 1. Decision

Focus first on writing a computational paper from the current work. Do not try to complete the full research gap before writing.

The current project already has enough material for a defensible computational biology / bioinformatics manuscript if the claims are cleaned up and the result families are reported honestly. The larger research gap described in `docs/RESEARCH_GAP.md` should be framed as limitations and future work, not as a blocker for the first paper.

## 2. Why Paper First

The recommended path is paper first because:

- The realistic timeline is 4-8 weeks.
- There is no wet-lab validation available before submission.
- The existing work already includes multiple model families, ablation results, off-target analysis, and a final guide-design output.
- The main risk is not lack of experiments; it is inconsistent reporting across target variables, validation strategies, and scripts.
- Completing the full research gap would require additional work such as wet-lab validation, cross-species transfer, calibrated uncertainty, and a closed-loop experimental feedback workflow.

The paper should therefore present the current work as a computational guide-design framework for bacterial CRISPRi, with clear limitations.

## 3. Source-of-Truth Files

Use these files and folders as the main references for writing and future cleanup:

- `docs/MASTER_RESULTS.md`
- `docs/RESEARCH_GAP.md`
- `experiments/exp06_normalized_merf/`
- `experiments/exp07_merf_tuning/`
- `experiments/exp08_enhanced_merf/`
- `outputs/final_guide_predictions/`

Treat `docs/MASTER_RESULTS.md` as the primary authority for result interpretation and metric reporting.

## 4. Critical Reporting Rule

Do not mix normalized-efficiency results with raw-log2FC gene-stratified results.

These are separate result families:

| Result family | Target | Validation | Correct use |
| --- | --- | --- | --- |
| Normalized efficiency MERF | 0-1 normalized efficiency | dataset-level / non-gene-stratified workflows | Main guide-scoring and final prediction pipeline results |
| Raw log2FC benchmark | raw log2FC | gene-stratified validation | Honest model-comparison and ablation results |

Do not quote Spearman around 0.75-0.78 and R2 around 0.52-0.55 as if they came from one unified experiment. They came from different workflows and must be described separately.

Recommended reporting language:

- Normalized efficiency: MERF achieved Spearman rho = 0.752 and R2 = 0.364; tuned MERF with gene-context features reached best CV R2 = 0.546.
- Raw log2FC gene-stratified benchmark: the best ensemble achieved Spearman rho = 0.466 and R2 = 0.183.

## 5. Proposed Paper Structure

Use the paper to tell a clean computational story:

1. Introduction
   - Bacterial CRISPRi guide efficiency depends on guide sequence and gene context.
   - Existing approaches are limited by leakage-prone validation, limited specificity integration, and weak reproducibility.

2. Related Work
   - Yu et al. MERF bacterial CRISPRi work.
   - Rousset, Cui, and Wang CRISPRi datasets.
   - Classical ML, deep learning, GNN, and off-target guide-design approaches.

3. Methods
   - Dataset curation and feature engineering.
   - Guide-level sequence features.
   - Gene-context features such as operon context, gene length, expression, GC content, and thermodynamic features.
   - MERF, tree models, GNN/deep-learning variants, and ensemble models.
   - Validation strategies and why gene-stratified validation matters.

4. Results
   - Report normalized-efficiency MERF results separately from raw-log2FC benchmarks.
   - Present ablation/model-comparison results under strict gene-stratified validation.
   - Highlight the effect of validation strategy on apparent performance.

5. Specificity / Off-Target Analysis
   - Describe Bowtie-based off-target scoring as a specificity analysis.
   - Present off-target features as a practical guide-ranking component or future integration layer.

6. Guide-Design Output
   - Present the final *E. coli* guide library.
   - Report 26,278 ranked gRNAs from `outputs/final_guide_predictions/`.
   - State PAM, guide length, GC filter, and score threshold clearly.

7. Limitations and Future Work
   - No wet-lab validation yet.
   - No proven cross-species generalization yet.
   - Off-target specificity is analyzed but not fully optimized jointly with efficiency.
   - Reproducibility and packaging still need cleanup.
   - Calibration and uncertainty-aware prediction remain future work.

## 6. Proposed Future Repo / Document Edits

These are proposed future changes only. They should not be executed until reviewed and approved.

Documentation-only cleanup first:

- Update `README.md` so it does not overclaim the final model metrics.
- Create a manuscript outline or manuscript draft under `docs/`.
- Create a clean result table that separates normalized-efficiency results from raw-log2FC gene-stratified results.
- Add a short reproducibility note explaining which scripts are canonical and which are archived experiments.

Optional code work after approval:

- Add a specificity-aware ranking step that combines predicted efficiency with Bowtie-derived off-target burden.
- Add smoke-test commands for the guide-design pipeline.
- Add a reproducibility script or small example command set.

Optional analysis after approval:

- Summarize off-target distributions from existing outputs.
- Create final publication figures from existing result files.
- Audit every manuscript number against `docs/MASTER_RESULTS.md`.

## 7. Explicit Do Not Touch Yet List

Do not perform any of the following until the plan is reviewed and approved:

- No source code edits.
- No rerunning long MERF training.
- No deleting archive folders or result folders.
- No changing existing experiment outputs.
- No rewriting notebooks.
- No changing saved model bundles.
- No changing final guide prediction files.

## 8. Review Checklist Before Any Future Execution

Before making future documentation, analysis, or code changes:

- Confirm all reported metrics match `docs/MASTER_RESULTS.md`.
- Confirm no manuscript claim combines incompatible experiments.
- Confirm whether a change is documentation-only, analysis-only, or code-changing.
- Confirm expected output files before running any script.
- Confirm long-running jobs are actually necessary before starting them.

## 9. Recommended Immediate Next Steps

After this planning document is reviewed, the safest next step is documentation cleanup:

1. Fix overclaiming in `README.md`.
2. Create a paper outline in `docs/`.
3. Create a clean results table for the manuscript.
4. Draft the Methods and Results sections using `docs/MASTER_RESULTS.md` as the source of truth.
5. Leave code changes for a separate reviewed step.

## 10. Assumptions

- No code changes are being made as part of this action plan.
- The first created artifact is this planning Markdown file.
- The default plan path is `docs/PAPER_FIRST_ACTION_PLAN.md`.
- The paper-first direction remains the recommended path.
- The full research gap should be positioned as future work unless wet-lab validation or cross-species data become available.
