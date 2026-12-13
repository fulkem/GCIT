# Production workflow entry point

The production experiment uses six GEO accessions, exact versioned GENCODE v43 mapping, five frozen graph resources, three fold-specific gene universes, and a fixed 216-task grid. It uses deposited endpoint DE statistics for concordance rather than refitting an endpoint DESeq2 model. The earlier generic fresh-study planning instructions are superseded by the documented production workflow.

Start with [REPRODUCE.md](../../REPRODUCE.md). Sections 1–3 describe code tests and aggregate-results verification that can be performed without the original interaction data. Section 4 is conditional on exact original inputs.

`preflight.sh` validates prepared inputs, runs tests, builds rewires and creates the production task list. `make_tasks.py` fixes the matched parameters (64 hidden units, 32 embedding dimensions, 200 epochs, two references, three variants, 12 seeds). `run_task.py` executes a single task. `audit.py` verifies completion. Use `../../gcit_eval_v1/run_evaluation_v2.sh` for the production evaluator rather than treating historical evaluator tools as interchangeable.
