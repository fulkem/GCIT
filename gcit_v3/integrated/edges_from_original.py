"""Export the ORIGINAL interactome graphs (full 18,038-gene analysis) as gene_a/gene_b
edge lists for prepare.py, instead of re-downloading interactome releases.

Why this is exact: the expression filter (CPM >= 1 in >= 3 samples AND summed count >= 10)
can only admit more genes when more samples are added. Every fold-specific universe uses a
subset of the 24 samples, so it is a subset of the original full-data universe U (18,038).
The original graphs, restricted to U, therefore contain every edge any fold can use,
built from the exact releases and identifier mapping reported in the manuscript.
"""
import argparse
from pathlib import Path
import pandas as pd
from kras_gcit.config import INTERACTOMES
from kras_gcit.data import load_manifest, domain_record, load_prepared_scaffold


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--original-manifest', required=True,
                   help='processed manifest of the ORIGINAL full-universe (18,038-gene) analysis')
    p.add_argument('--line', default='HCT116', help='any line; graphs are identical across lines')
    p.add_argument('--out-dir', required=True)
    a = p.parse_args()
    rows = load_manifest(a.original_manifest)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=False)
    for inter in INTERACTOMES:
        names, e, meta = load_prepared_scaffold(domain_record(rows, a.line, inter)['path'])
        df = pd.DataFrame({'gene_a': [names[int(u)] for u in e[0]], 'gene_b': [names[int(v)] for v in e[1]]})
        df.to_csv(out / f'{inter}.tsv', sep='\t', index=False)
        print(inter, 'nodes', len(names), 'edges', len(df))
    print('Expected after mapping (manuscript): STRING 155086, HIPPIE 565764, BioGRID 81293, '
          'OmniPath 22711, IntAct 396531 on 18,038 genes')


if __name__ == '__main__':
    main()
