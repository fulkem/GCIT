Sample provenance manifests for the GCIT retrospective study.

24 temporal RNA-seq samples: GSE249954 (HCT116), GSE250117 (LS174T), GSE250118 (SW480), part of GSE250119. One control and one siKRAS sample per cell line and time (12, 24, 48, 72 h).
20 separate replicated endpoint samples: GSE254832, GSE254833, GSE283752. Four HCT116, four LS174T, six SW480 and six SW837; SW837 is descriptive only. Endpoint samples are not used for temporal fitting.

The TSV manifests record GEO identifiers and count-column mappings. They do not contain expression matrices. Paths are relative to the repository/workspace root and refer to outputs of gcit_standardize_geo_v3.py. Original source fingerprints are in ../provenance/input_sources.tsv and geo_SHA256SUMS. GENCODE v43 exact-version mapping is used for longitudinal import.

See ../REPRODUCE.md for input requirements and conditional reconstruction. The download script can retrieve current provider files but cannot guarantee the original mutable snapshots.
