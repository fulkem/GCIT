from pathlib import Path
import pytest
from kras_gcit.eval_utils import require_confirmatory_predictions_complete


def test_confirmatory_blind_fails_closed_when_outputs_incomplete(tmp_path):
    with pytest.raises(RuntimeError, match="CONFIRMATORY BLIND ACTIVE"):
        require_confirmatory_predictions_complete(tmp_path, ["LS174T", "SW480"])


def test_development_target_not_blocked(tmp_path):
    require_confirmatory_predictions_complete(tmp_path, ["HCT116"])
