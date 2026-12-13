"""Review additions: fold universes nest in the full-data universe; original graphs export exactly."""
import sys, subprocess, os, json
from pathlib import Path
import numpy as np, pandas as pd, pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'integrated'))
from prepare import prepare_fold, build_graphs
from check_reproduction import full_universe
from kras_gcit.config import CELL_LINES, TIMES, INTERACTOMES


def sparse_fixture(seed):
    rng = np.random.default_rng(seed)
    m = pd.DataFrame([dict(sample=f'{l}_{t}_{c}', gsm=f'GSM{i+100}', cell_line=l, time_h=t, condition=c)
                      for i, (l, t, c) in enumerate((l, t, c) for l in CELL_LINES for t in TIMES for c in ('siControl', 'siKRAS'))])
    lam = rng.gamma(0.3, 20, (400, 1)) * rng.uniform(0, 2, (400, 24))   # many near-threshold genes
    x = pd.DataFrame(rng.poisson(lam), index=[f'g{i:03d}' for i in range(400)], columns=m['sample'])
    x.iloc[0] += 10**6                                                      # keep library sizes nonzero
    return x, m


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_fold_universe_is_subset_of_full_universe(seed):
    x, m = sparse_fixture(seed)
    full = full_universe(x)
    for t in CELL_LINES:
        obs, _ = prepare_fold(x, m, t)
        assert set(obs.gene) <= full


def test_edges_from_original_roundtrip(tmp_path):
    genes = [f'g{i}' for i in range(10)]
    edges = tmp_path / 'edges'; edges.mkdir()
    for inter in INTERACTOMES:
        pd.DataFrame(dict(gene_a=genes[:-1], gene_b=genes[1:])).to_csv(edges / f'{inter}.tsv', sep='\t', index=False)
    orig = tmp_path / 'orig'; orig.mkdir()
    man = build_graphs(edges, genes, orig); (orig / 'manifest.json').write_text(json.dumps(man))
    env = dict(os.environ, PYTHONPATH=f'{ROOT}/src:{ROOT}/tools:{ROOT}/integrated')
    subprocess.run([sys.executable, str(ROOT / 'integrated/edges_from_original.py'), '--original-manifest',
                    str(orig / 'manifest.json'), '--out-dir', str(tmp_path / 'out')], env=env, check=True)
    for inter in INTERACTOMES:
        e = pd.read_csv(tmp_path / 'out' / f'{inter}.tsv', sep='\t')
        assert set(map(frozenset, zip(e.gene_a, e.gene_b))) == set(map(frozenset, zip(genes[:-1], genes[1:])))
