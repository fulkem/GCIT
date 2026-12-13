# Validation status and reproducibility limitations

This file records the scope of the evidence supporting the software snapshot. It is not a certification of scientific correctness, legal clearance or independent full-data reproduction.

| Validation | Result and scope |
|---|---|
| Production run inventory | 216 completion manifests checked against 17 original training-source/configuration fingerprints, as recorded in the experiment validation |
| Regression suite | 55 passed in 72.53 s in the existing VALAR environment; no claim of a clean-environment replay |
| Evaluation artifacts | All 110 original evaluation members verified in the private backup, including six timing tables; only 103 of these artifacts are distributed in the reduced results candidate |
| Analysis source identity | Two included original analysis scripts matched the original VALAR copies at verification time |
| Aggregate deposit | Preserved candidate checksums and eight table row counts verified; paired seed tests and arithmetic checked from saved outputs |
| Numerical renderer | 349 numeric cells regenerated from 11 input files in the preserved results candidate |
| Endpoint direction | Count-based contrast agreement documented in `provenance/ENDPOINT_ORIENTATION.md` |
| Exact source/graph reconstruction | Not independently established; mutable snapshots and nondistributed inputs remain a limitation |
| Figure code and manuscript | Final plotting code and manuscript are not part of this source snapshot |

A regression summary, stored-output test or file checksum is not independent reproduction of the full experiment. The results checks were executed on a preserved dataset candidate, not on a newly downloaded final Zenodo record. The source snapshot contains no complete raw-data replay, graph arrays, model weights or gene-level predictions.

The accompanying dataset DOI [10.5281/zenodo.25163898](https://doi.org/10.5281/zenodo.25163898) was reserved. The source resource limitations are described in [THIRD_PARTY.md](THIRD_PARTY.md).

Machine-readable original validation and later documentation/aggregate checks are recorded in `provenance/release_candidate_validation.json`.
