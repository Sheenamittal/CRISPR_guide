# Guide-Net: Bacterial CRISPRi Guide Efficiency Prediction

**Organism:** *E. coli* K-12 MG1655 (NC_000913.3)  
**Target variable:** log2FC (more negative = stronger repression)  
**Dataset:** 170,596 gRNA entries from Rousset (E75), Cui (E18), and Wang screens  
**Final model:** MERF (Mixed-Effect Random Forest) — Spearman ρ = 0.75, R² = 0.55  
**Final output:** 26,278 ranked gRNAs for *E. coli* genome

---

## Repository Structure

```
.
├── data/
│   ├── raw/            ← 3 CRISPRi datasets + expression + operons
│   ├── genome/         ← NC_000913.3.fasta + .gff3
│   └── processed/      ← gene_feature_map.tsv, features_dataset.csv
│
├── src/
│   ├── feature_engineering.py         ← builds guide/gene features
│   ├── models/
│   │   ├── MERF_crispri.py            ← FINAL model (gene-stratified CV)
│   │   ├── MERF_crispri_with_visualizations.py
│   │   ├── median_subtracting_model.py
│   │   ├── median_subtracting_model_DL.py
│   │   ├── gnn_script.py
│   │   ├── merf_cripsri_off_targetting.py
│   │   └── ensemble/
│   ├── guide_design/
│   │   ├── tune_merf_with_feature.py  ← trains/tunes model bundle
│   │   └── gRNA_design.py             ← generates ranked gRNA predictions
│   └── off_target/
│       ├── bowtie_offtargeting.py     ← Bowtie-based off-target scoring
│       └── visual.py
│
├── experiments/
│   ├── exp01_eda/                     ← exploratory analysis
│   ├── exp02_feature_engineering/     ← feature set notebooks (Step1 + FLAML)
│   ├── exp03_data_fusion/             ← multi-dataset fusion experiments
│   ├── exp04_merf_main/               ← MERF with hyperopt (gene-stratified 10-fold)
│   ├── exp05_deep_learning/           ← CNN/GRU deep learning results
│   ├── exp06_normalized_merf/         ← *** KEY: Spearman=0.7517 (Sep 7 2025) ***
│   ├── exp07_merf_tuning/             ← *** KEY: R²=0.5461 (Sep 8 2025) ***
│   ├── exp08_enhanced_merf/           ← enhanced MERF + SHAP + ensemble
│   └── exp09_ml_comparison/           ← RF/XGBoost/LightGBM comparison (Apr 2025)
│
├── outputs/
│   └── final_guide_predictions/       ← 26,278 ranked gRNAs (grna_predictions.csv)
│
├── docs/
│   ├── MASTER_RESULTS.md              ← all experiments documented with exact numbers
│   ├── REPO_DEEP_DIVE.md              ← full codebase map
│   ├── RESEARCH_GAP.md               ← publication gaps and novelty analysis
│   ├── PRJ4_SheenaMittal.pdf         ← full project report
│   └── Ablation Study.docx           ← 1,468 model runs ablation
│
├── archive/                           ← original folders (preserved, not deleted)
├── requirements.txt
└── README.md
```

---

## Quick Start: Reproduce the Final Guide Predictions

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train/tune model (takes ~12 hours — skip if model bundle exists)
python src/guide_design/tune_merf_with_feature.py

# 3. Generate guide predictions
python src/guide_design/gRNA_design.py \
    --fasta data/genome/NC_000913.3.fasta \
    --gff data/genome/NC_000913.3.gff3 \
    --model experiments/exp07_merf_tuning/final_best_merf_bundle_with_features \
    --gene_features data/processed/gene_feature_map.tsv \
    --guide_length 20 \
    --pam NGG \
    --top_n 3 \
    --min_score 0.4 \
    --min_gc 30 \
    --max_gc 85 \
    --output_dir outputs/final_guide_predictions/

# Output: outputs/final_guide_predictions/grna_predictions.csv (~26,278 guides)
```

---

## Key Results

| Model | Spearman ρ | R² | Notes |
|---|---|---|---|
| MERF (normalized, dataset-split CV) | **0.7517** | 0.3636 | exp06 — Sep 7 2025 |
| MERF (tuned, GridSearchCV) | — | **0.5461** | exp07 — Sep 8 2025 |
| Random Forest (gene-stratified) | 0.372 | 0.129 | ablation baseline |
| XGBoost (gene-stratified) | 0.434 | 0.199 | ablation |
| Ensemble (gene-stratified) | 0.466 | 0.183 | ablation |

**Top SHAP features (in order):** distance to start codon → nucleotide positions 24/25/28 → gene expression TPM → operon context → MFE seed region

**Critical finding:** Gene-stratified CV is essential — random CV inflates all models significantly.

---

## Dependencies

**Python:** pandas, numpy, scipy, scikit-learn, merf, xgboost, lightgbm, hyperopt, shap, torch, pytorch_lightning, tensorflow, biopython, viennarna, tqdm

**External tools:**
- ViennaRNA (`RNAduplex`, `RNAfold`) — for thermodynamic features
- Bowtie (`bowtie`, `bowtie-build`) — for off-target scoring

---

## Reference

Yu et al. (2024). *Mixed-effect random forest for bacterial CRISPRi guide prediction.* Genome Biology.  
This work extends Yu et al. with: (1) expanded feature set including operon context and off-target scores, (2) systematic comparison of 10+ model families, (3) demonstration that gene-stratified CV dramatically changes conclusions vs. random CV, (4) scalable guide design pipeline for *E. coli*.
