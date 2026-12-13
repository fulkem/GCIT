# Historical execution helpers

The Slurm selection and architecture-screening helpers in this directory are retained for implementation history and regression coverage. They are not the entry points for the production comparison, which uses a fixed roadmap and `../integrated/preflight.sh`, `../integrated/make_tasks.py`, and `../integrated/run_task.py` as described in the [root reproduction guide](../../REPRODUCE.md).

The earlier architecture-screening branch includes `submit_architecture_es_screen.sh`, `run_archscreen_selection_*` and `run_archscreen_refit_*`. The single-architecture compatibility branch includes `submit_slurm_pipeline.sh`, `run_selection_*` and `run_refit_*`. Their input and scheduler contracts differ from the production workflow. They require their own data and task manifests, which are not supplied. No historical launch command is required to verify the deposited results.
