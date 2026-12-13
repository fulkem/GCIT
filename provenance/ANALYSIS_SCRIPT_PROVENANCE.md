# Analysis script provenance

`analysis_scripts.sha256` records two original analysis scripts: `gcit_direction_audit_v1/response_direction_audit.py` and `gcit_publication_v1/summarize_results.py`. Their hashes matched the VALAR copies at release verification. This establishes identity at comparison time, not independent proof of the bytes executed in every earlier run. Original verification logs are retained in private validation evidence.

The 17 training-code/configuration fingerprints are in `frozen_training_code.sha256`. `frozen_tasks.tsv` and `frozen_selection.tsv` describe the original run grid with relative paths and are not executable task manifests for a new workspace.

`make_exact_mapping.py`, `verify_results_deposit.py`, `verify_private_evaluation.py` and `verify_endpoint_orientation.py` are release-preparation/verification helpers, not original training algorithms. The mapping adapter was fixture-tested, not validated through complete independent real-data replay. `verify_deposited_statistics.py` is an additional results-only release helper: it recalculates statistics and arithmetic from stored aggregate tables, not raw predictions. The endpoint orientation helper compares deposited LFC directions against normalized count contrasts. It does not refit DESeq2 or evaluate model signs.

The preliminary plotting code is excluded. No final figure-generation or manuscript source is included. Private archive and raw-input-dependent utilities are retained as source records, not advertised as runnable with the reduced results deposit.
