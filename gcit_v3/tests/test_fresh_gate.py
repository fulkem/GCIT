import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from test_reproduction_gate import full_gate
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'integrated'))
from check_fresh import validate,verify_stamp


def fresh(root):
    d=root.parent
    validate(d/'counts.tsv',d/'samples.tsv',d/'edges',root)


def test_fresh_no_archive_required(full_gate):
    import shutil
    _,root=full_gate
    shutil.rmtree(root.parent/'archive');shutil.rmtree(root.parent/'original')
    fresh(root);verify_stamp(root)
    assert (root/'FRESH_INPUT_PASS.json').exists()
    with (root.parent/'edges/STRING.tsv').open('a') as f:f.write('\n')
    with pytest.raises(ValueError,match='source inputs changed'):verify_stamp(root)


def test_fresh_rejects_modified_graph(full_gate):
    _,root=full_gate;fresh(root);p=root/'HCT116/graphs/STRING/dataset.npz'
    with np.load(p) as z:e=z['static_edges'][:,1:]
    np.savez_compressed(p,static_edges=e)
    with pytest.raises(ValueError,match='edges differ'):fresh(root)
    assert not (root/'FRESH_INPUT_PASS.json').exists()
