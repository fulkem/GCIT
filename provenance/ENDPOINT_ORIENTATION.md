# Supplementary endpoint differential-expression contrast verification

This is a quality-control check of the deposited endpoint contrast, not model accuracy. The primary temporal data are GSE249954, GSE250117 and GSE250118 (GSE250119; Martins et al. 2024, Research Square preprint, https://doi.org/10.21203/rs.3.rs-3752760/v3; PMID 38410476). The separate replicated endpoint datasets below were not used for temporal training.

GEO GSE254832 (HCT116), GSE254833 (LS174T) and GSE283752 (SW480/SW837)
document siKRAS and siControl conditions. The source study (Martins et al.,
Scientific Reports 15, 14329, 2025; https://doi.org/10.1038/s41598-025-94549-2)
describes up- and down-regulation in siKRAS relative to controls.
GEO series descriptions alone do not specify the exact DESeq2 coefficient.

A descriptive check used the original standardized endpoint counts and deposited DE tables. Those count and DE matrices are not included in the reduced results deposit or software repository. Size factors
were computed by median ratios to per-gene geometric means over genes with
positive counts in every sample. The sign of log2((mean normalized siKRAS
+1)/(mean normalized control+1)) was compared to deposited log2FoldChange.
Finite nonzero pairs only; DEG means padj <= 0.05 and |LFC| >= 1, without
network filtering. No DESeq2 fitting or p-value recomputation was performed.

| Target | Nonzero pairs | Spearman rho | DEG signs agreeing / eligible DEGs |
|---|---:|---:|---:|
| HCT116 | 30031 | 0.970046 | 761/761 |
| LS174T | 30984 | 0.967547 | 457/457 |
| SW480 | 25586 | 0.966405 | 1087/1087 |

This provides direct empirical confirmation of the direction convention
(siKRAS relative to siControl) for the deposited endpoint tables used here.
It does not establish the exact DESeq2 model formula or coefficient name.
The helper `../verify_endpoint_orientation.py` requires the original standardized endpoint count and DE tables. It cannot rerun on the aggregate-results deposit alone. The GCIT direction audit uses a different, network-restricted
gene universe and compares observed 72 h longitudinal direction to endpoint
direction. It is not a signed model prediction. SW837 remains descriptive only.

Sources:
- https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE254832
- https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE254833
- https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE283752
- https://pmc.ncbi.nlm.nih.gov/articles/PMC12022182/
