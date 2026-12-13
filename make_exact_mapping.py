"""Construct the exact versioned GENCODE mapping used in the frozen count import."""
import argparse, gzip, re, csv
from pathlib import Path
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--gtf", type=Path, required=True)
    p.add_argument("--standardized", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a=p.parse_args()
    genes=set()
    with gzip.open(a.gtf,"rt") as f:
        for line in f:
            if line.startswith("#"): continue
            cols=line.rstrip("\n").split("\t")
            if len(cols)==9 and cols[2]=="gene":
                m=re.search(r'gene_id "([^"]+)"',cols[8])
                if m is None: raise ValueError("gene_id absent")
                genes.add(m.group(1))
    sets=[]
    for cell in ("HCT116","LS174T","SW480"):
        with (a.standardized/f"temporal_{cell}_counts.tsv").open() as f:
            ids=[r["source_id"] for r in csv.DictReader(f,delimiter="\t")]
        if len(ids)!=len(set(ids)): raise ValueError("duplicate source ID")
        sets.append(set(ids))
    if not (sets[0]==sets[1]==sets[2] and sets[0]<=genes):
        raise ValueError("exact gene support mismatch")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x") as f:
        f.write("source_id\tgene\n")
        for g in sorted(sets[0]): f.write(f"{g}\t{g}\n")
    print("EXACT_MAPPING_PASS",len(sets[0]))
if __name__=="__main__": main()
