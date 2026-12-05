# Conference Abstract — Genomic Mechanisms of Disease 2027

**Title:** Guide-Net: mixed-effect modelling separates guide efficiency from gene fitness in pooled CRISPRi screens

**Author:** Sheena Mittal

**Abstract (~1,605 characters — limit 1,700):**

Pooled CRISPR interference (CRISPRi) depletion screens confound two signals: how effectively a guide represses its target, and the fitness cost of silencing that gene. Predictors trained on them can learn gene identity instead of guide biology.

We developed Guide-Net, a mixed-effect random forest (MERF) framework that models per-gene depletion as a random effect, separating gene-level baseline from guide-intrinsic signal. We trained it on three *E. coli* K-12 CRISPRi screens (170,596 guides, 4,430 genes) with sequence, thermodynamic, positional, operon, expression and off-target features. On normalized guide efficiency, MERF reached Spearman rho = 0.75, and among ten model families (1,468 fits) it was the best single model at ranking guides within a gene, the task that matters for guide selection.

Crucially, MERF held up under strict gene-stratified validation, where whole genes are held out, showing the smallest performance drop of any model. Standard models that looked stronger under random splits collapsed (random forest: 0.76 to 0.37; XGBoost: 0.74 to 0.39), revealing that their apparent accuracy came from memorizing gene identity. SHAP analysis of MERF's guide-intrinsic component identified distance to the start codon and PAM-proximal seed nucleotides as the dominant determinants, ahead of GC content. Applied genome-wide, Guide-Net provides 26,278 ranked candidate guides for *E. coli* K-12 MG1655.

Beyond bacteria, these results show that for any grouped genomic data, modelling group structure and validating on held-out groups is what separates real performance from leakage.
