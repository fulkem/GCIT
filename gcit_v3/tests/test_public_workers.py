from pathlib import Path


def test_worker_scripts_do_not_require_historical_repo():
    root = Path(__file__).resolve().parents[1]
    for name in ('run_selection_task.sh','run_selection_worker.sh','run_refit_task.sh','run_refit_worker.sh'):
        text = (root/'scripts'/name).read_text()
        assert '${REPO:?}' not in text
        assert '${REPO:+$REPO/src:}' in text
