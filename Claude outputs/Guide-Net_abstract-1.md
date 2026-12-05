# Conference Abstract — Genomic Mechanisms of Disease 2027

**Title:** Guide-Net: separating guide efficiency from gene effects in bacterial CRISPRi screens

**Author:** Sheena Mittal

**Abstract:**

CRISPR interference (CRISPRi) is widely used for gene knockdown in bacteria, but picking guide RNAs that work well is still largely trial and error. One reason is that pooled depletion screens, the main source of training data, measure two things at once: how strongly a guide represses its target, and how important that gene is for growth. Models that ignore this tend to learn which genes are essential rather than what makes a good guide.

Guide-Net addresses this with a mixed-effect random forest (MERF). Guide features are modelled as fixed effects, while each gene gets its own random effect that absorbs its baseline depletion. We combined three *E. coli* K-12 CRISPRi screens (170,596 guides, 4,430 genes) and built features covering sequence, RNA thermodynamics, guide position, operon structure, gene expression and off-target potential.

MERF achieved a Spearman correlation of 0.75 on normalized guide efficiency. When entire genes were held out during validation, MERF lost less performance than any other model we tested, and it was the best single model at ranking guides for the same gene, which is the choice that matters in practice. SHAP analysis showed that distance from the start codon and the nucleotides in the PAM-proximal seed region had the largest influence on repression, more than overall GC content. Gene expression and operon context also contributed. Using the final model, we scored the whole *E. coli* K-12 MG1655 genome and produced a ranked list of 26,278 candidate guides.

Our results suggest that accounting for gene-level effects is necessary for guide-efficiency models that generalize to new genes.
