from __future__ import annotations
import json
from pathlib import Path
import numpy as np

from kras_gcit.config import FrozenConfig, CELL_LINES, INTERACTOMES
from kras_gcit.data import load_graph_full_universe, degree_from_edges
from kras_gcit.utils import edge_hash
from kras_gcit.rewire import degree_sequence_overlap_floor, SWAP_MULTIPLIER, SURVIVAL_SLACK


_REAL_MULTIGRAPH_CACHE = {}


def load_cfg(path=None):
    if not path:
        return FrozenConfig()
    x = json.loads(Path(path).read_text())
    base = FrozenConfig().__dict__.copy()
    base.update(x.get('training', x))
    return FrozenConfig(**{
        k: v for k, v in base.items() if k in FrozenConfig.__dataclass_fields__
    })


def sources_for_target(target):
    return [x for x in CELL_LINES if x != target]


def rewired_path(root, inter, seed, phase):
    tag = (
        f'selection_seed_{int(seed)}.npz'
        if phase == 'selection'
        else f'seed_{int(seed):02d}.npz'
    )
    return Path(root) / inter / tag


def real_multigraph(rows, obs, line):
    key = (id(rows), id(obs), str(line))
    if key not in _REAL_MULTIGRAPH_CACHE:
        real, deg, metas = [], [], {}
        for inter in INTERACTOMES:
            e, m = load_graph_full_universe(rows, line, inter, obs.genes)
            real.append(e)
            deg.append(degree_from_edges(len(obs.genes), e))
            metas[inter] = {'real': m, 'real_hash': edge_hash(e)}
        _REAL_MULTIGRAPH_CACHE[key] = (real, np.stack(deg, axis=1), metas)
    return _REAL_MULTIGRAPH_CACHE[key]


def union_scaffold_mask(rows, obs, line):
    _, degree_matrix, _ = real_multigraph(rows, obs, line)
    return np.any(degree_matrix > 0, axis=1)


def multigraph_for_variant(rows, obs, line, variant, seed, rewired_root=None, phase='final'):
    real, degree_matrix, metas = real_multigraph(rows, obs, line)
    if variant in ('real', 'nograph'):
        return real, degree_matrix, metas
    if variant != 'rewired':
        raise ValueError(variant)
    if rewired_root is None:
        raise ValueError('rewired_root required')

    out = []
    for inter, e in zip(INTERACTOMES, real):
        p = rewired_path(rewired_root, inter, seed, phase)
        if not p.exists():
            raise FileNotFoundError(p)
        meta_path = p.with_suffix('.json')
        if not meta_path.exists():
            raise FileNotFoundError(meta_path)
        z = np.load(p, allow_pickle=False)
        if 'edge_index' not in z:
            raise RuntimeError(f'edge_index missing from {p}')
        ee = z['edge_index'].astype(np.int64)
        meta = json.loads(meta_path.read_text())

        if meta.get('parent_edge_hash') != edge_hash(e):
            raise RuntimeError(f'parent mismatch {p}')
        floor = degree_sequence_overlap_floor(e, len(obs.genes)); gate = min(1.0, floor + SURVIVAL_SLACK)
        if float(meta.get('swap_multiplier', -1)) < SWAP_MULTIPLIER: raise RuntimeError(f'stale rewire {p}')
        if abs(float(meta.get('degree_overlap_floor', float('nan'))) - floor) > 1e-12: raise RuntimeError(f'floor mismatch {p}')
        if abs(float(meta.get('survival_slack', float('nan'))) - SURVIVAL_SLACK) > 1e-12: raise RuntimeError(f'slack mismatch {p}')
        if abs(float(meta.get('survival_gate_threshold', float('nan'))) - gate) > 1e-12: raise RuntimeError(f'gate mismatch {p}')
        if float(meta.get('survival_fraction', 1.0)) > gate + 1e-15: raise RuntimeError(f'survival above gate {p}')
        if not bool(meta.get('degree_preserved', False)):
            raise RuntimeError(f'degree not preserved {p}')
        if not np.array_equal(
            degree_from_edges(len(obs.genes), e),
            degree_from_edges(len(obs.genes), ee),
        ):
            raise RuntimeError(f'degree sequence mismatch {p}')

        out.append(ee)
        metas[inter]['rewired'] = meta
    return out, degree_matrix, metas
