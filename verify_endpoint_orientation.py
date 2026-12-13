"""Descriptive orientation check on frozen standardized endpoint tables; no DE fit."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

def check(root):
    for t in ("HCT116","LS174T","SW480"):
        c=pd.read_csv(root/f"endpoint_{t}_counts.tsv",sep="\t").set_index("source_id")
        d=pd.read_csv(root/f"endpoint_{t}_deposited_de.tsv",sep="\t").set_index("source_id")
        if not c.index.is_unique or not d.index.is_unique:
            raise ValueError("duplicate source identifiers")
        x=c.to_numpy()
        valid=(x>0).all(axis=1)
        gm=np.exp(np.log(x[valid]).mean(axis=1))
        sf=np.median(x[valid]/gm[:,None],axis=0)
        norm=c/sf
        ct=norm.filter(like="_Control_").mean(axis=1)
        kd=norm.filter(like="_KRAS_").mean(axis=1)
        j=d.join(np.log2((kd+1)/(ct+1)).rename("count_ratio"))
        j=j[np.isfinite(j.log2FoldChange)&np.isfinite(j.count_ratio)]
        j=j[(j.log2FoldChange!=0)&(j.count_ratio!=0)]
        deg=j[(j.padj<=.05)&(j.log2FoldChange.abs()>=1)]
        n=int((np.sign(deg.log2FoldChange)==np.sign(deg.count_ratio)).sum())
        print(t,len(j),spearmanr(j.log2FoldChange,j.count_ratio).statistic,n,len(deg))
        if not len(deg) or n!=len(deg):
            raise ValueError("orientation check differs from frozen result")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("standardized",type=Path)
    check(p.parse_args().standardized)
