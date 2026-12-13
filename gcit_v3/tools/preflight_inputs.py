#!/usr/bin/env python
from __future__ import annotations
import argparse
from kras_gcit.config import CELL_LINES, FINAL_SEEDS
from kras_gcit.data import load_observed, load_manifest
from common import multigraph_for_variant


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--observed-gene-table', required=True)
    ap.add_argument('--processed-manifest', required=True)
    ap.add_argument('--rewired-root', required=True)
    a = ap.parse_args()

    obs = load_observed(a.observed_gene_table)
    rows = load_manifest(a.processed_manifest)

    checked = 0
    # Selection rewire, seed 12345, for all lines.
    for line in CELL_LINES:
        multigraph_for_variant(rows, obs, line, 'rewired', 12345, a.rewired_root, 'selection')
        checked += 1
    # Final rewires, all 12 seeds, for all lines.
    for seed in FINAL_SEEDS:
        for line in CELL_LINES:
            multigraph_for_variant(rows, obs, line, 'rewired', seed, a.rewired_root, 'final')
            checked += 1

    print(f'PASS: rewired input contract validated for {checked} line/phase/seed bundles')
    print('Required keys/metadata, parent hashes and degree sequences all match.')


if __name__ == '__main__':
    main()
