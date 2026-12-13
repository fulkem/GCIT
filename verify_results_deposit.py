"""Verify the included results-only deposit, not raw prediction reproduction."""
import argparse, hashlib
from pathlib import Path
import pandas as pd
def main():
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args()
    root=a.root
    for line in (root/"SHA256SUMS").read_text().splitlines():
        h,name=line.split("  ",1)
        target=root/name
        if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest()!=h:
            raise ValueError(f"hash mismatch: {name}")
    d=root/"results/publication_tables_v1"
    counts={"learnability.tsv":180,"baseline_comparisons.tsv":1620,"topology_contrasts.tsv":540,
            "matched_methods.tsv":270,"seed_metrics.tsv":6480,"paired_seed_metrics.tsv":3240}
    for n,k in counts.items():
        x=pd.read_csv(d/"supplementary"/n,sep="\t")
        if len(x)!=k: raise ValueError(f"row count {n}: {len(x)} != {k}")
    x=pd.read_csv(root/"results/topological_excess_v1/topological_excess.tsv",sep="\t")
    if len(x)!=3600: raise ValueError("original topology row count")
    x=pd.read_csv(root/"results/fresh_evaluation_v2/endpoint/endpoint_metrics.tsv",sep="\t")
    if len(x)!=27: raise ValueError("endpoint row count")
    print("RESULTS_DEPOSIT_PASS",len(counts)+2,"row-count checks and all deposit hashes")
if __name__=="__main__":main()
