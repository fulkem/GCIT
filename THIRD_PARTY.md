# Third-party data sources and redistribution

The GCIT analysis uses the following external resources. The source repository contains references, sample metadata, file hashes and a small observed KRAS quality-control reference. It does not distribute the original interaction databases or their harmonized edge lists, prepared graph arrays, expression matrices, checkpoints or gene-level predictions. The accompanying aggregate-results deposit is separate from the software.

| Resource | Frozen source | Source |
|---|---|---|
| GEO | GSE249954, GSE250117, GSE250118, GSE254832, GSE254833, GSE283752 | https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html |
| STRING | v12.0 | https://version-12-0.string-db.org/cgi/access |
| BioGRID | 4.4.240 | https://downloads.thebiogrid.org/BioGRID/ |
| IntAct | snapshot | https://www.imexconsortium.org/about/ |
| HIPPIE | v2.3 | https://cbdm-01.zdv.uni-mainz.de/hippie/download/ |
| OmniPath | snapshot | https://omnipathdb.org/ |
| GENCODE | v43 (GRCh38.p13, Ensembl 109) | https://www.gencodegenes.org/human/release_43.html |
| HGNC | snapshot | https://www.genenames.org/download/archive/ |

The exact resource URLs and SHA-256 fingerprints are recorded in `provenance/input_sources.tsv`. GEO file hashes are recorded in `provenance/geo_SHA256SUMS`. HGNC, IntAct and OmniPath source URLs can return updated content. Their exact historical snapshot dates are not established by the distributed manifest alone. The hashes identify the inputs but do not make them available.

The source datasets and databases retain their respective providers' rights and attribution requirements. The primary temporal study is a Research Square preprint (Martins et al., 2024; [DOI 10.21203/rs.3.rs-3752760/v3](https://doi.org/10.21203/rs.3.rs-3752760/v3), [PMID 38410476](https://pubmed.ncbi.nlm.nih.gov/38410476/)); the associated endpoint study is [DOI 10.1038/s41598-025-94549-2](https://doi.org/10.1038/s41598-025-94549-2). A public download URL does not establish unrestricted redistribution rights. HIPPIE v2.3 redistribution permission has not been established in the supplied release record. OmniPath combines resources with distinct terms. Therefore, no HIPPIE/OmniPath data, derived edge lists or prepared/rewired graphs are distributed. Other original resource files are also excluded. The availability and redistribution terms of the exact frozen snapshots remain limitations on independent full-data reproduction.

