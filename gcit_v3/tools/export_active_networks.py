#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from kras_gcit.config import CELL_LINES, INTERACTOMES, HEADLINE_HORIZONS, HEADLINE_Q
from kras_gcit.data import load_observed,load_manifest,load_graph_full_universe,q_thresholds_for_line
from kras_gcit.eval_utils import mean_score, require_confirmatory_predictions_complete


def safe_div(a,b): return float(a/b) if b else np.nan


def transition_metrics(s0, st, sp):
    true_act=(~s0)&st; pred_act=(~s0)&sp
    true_de=s0&(~st); pred_de=s0&(~sp)
    act_tp=int(np.sum(true_act&pred_act)); act_fp=int(np.sum((~true_act)&pred_act)); act_fn=int(np.sum(true_act&(~pred_act)))
    de_tp=int(np.sum(true_de&pred_de)); de_fp=int(np.sum((~true_de)&pred_de)); de_fn=int(np.sum(true_de&(~pred_de)))
    intersec=int(np.sum(st&sp)); union=int(np.sum(st|sp))
    return {
        'predicted_activated':int(pred_act.sum()),'true_activated':int(true_act.sum()),
        'activated_precision':safe_div(act_tp,act_tp+act_fp),'activated_recall':safe_div(act_tp,act_tp+act_fn),'activated_f1':safe_div(2*act_tp,2*act_tp+act_fp+act_fn),
        'predicted_deactivated':int(pred_de.sum()),'true_deactivated':int(true_de.sum()),
        'deactivated_precision':safe_div(de_tp,de_tp+de_fp),'deactivated_recall':safe_div(de_tp,de_tp+de_fn),'deactivated_f1':safe_div(2*de_tp,2*de_tp+de_fp+de_fn),
        'future_active_edge_jaccard':safe_div(intersec,union),'future_active_pred':int(sp.sum()),'future_active_true':int(st.sum()),
    }


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--predictions-root',required=True)
    ap.add_argument('--observed-gene-table',required=True)
    ap.add_argument('--processed-manifest',required=True)
    ap.add_argument('--variant',choices=['real','rewired','nograph'],default='real')
    ap.add_argument('--targets',nargs='+',required=True,choices=CELL_LINES)
    ap.add_argument('--out-dir',required=True)
    a=ap.parse_args()
    require_confirmatory_predictions_complete(a.predictions_root, a.targets)

    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=False)
    obs=load_observed(a.observed_gene_table);rows=load_manifest(a.processed_manifest)
    summary=[]
    for target in a.targets:
        sources=[x for x in obs.by_line if x!=target]
        abs12=obs.frame(target,12).abs_z.to_numpy(float)
        thr=q_thresholds_for_line(obs,target,HEADLINE_Q,12)
        pred={h:mean_score(a.predictions_root,target,a.variant,h,column='abs_z_pred')[1] for h in HEADLINE_HORIZONS}
        source_future={h:np.mean(np.stack([obs.frame(s,h).abs_z.to_numpy(float) for s in sources]),axis=0) for h in HEADLINE_HORIZONS}
        for inter in INTERACTOMES:
            e,_=load_graph_full_universe(rows,target,inter,obs.genes);u,v=e
            for q,z0 in thr.items():
                on0=abs12>=z0;s0=on0[u]&on0[v]
                for h in HEADLINE_HORIZONS:
                    true_on=obs.frame(target,h).abs_z.to_numpy(float)>=z0
                    st=true_on[u]&true_on[v]

                    # GCIT predicted network.
                    pred_on=pred[h]>=z0
                    sp=pred_on[u]&pred_on[v]
                    row={'cell_line':target,'interactome':inter,'variant':a.variant,'target_time_h':h,'q':q,'reference':'gcit'}
                    row.update(transition_metrics(s0,st,sp)); summary.append(row)

                    # Persistence reference: nothing changes after 12 h.
                    row={'cell_line':target,'interactome':inter,'variant':a.variant,'target_time_h':h,'q':q,'reference':'persistence_12h'}
                    row.update(transition_metrics(s0,st,s0)); summary.append(row)

                    # Source-line consensus reference: same-gene mean future magnitude
                    # from the two source lines projected onto the target REAL scaffold.
                    src_on=source_future[h]>=z0
                    sp_src=src_on[u]&src_on[v]
                    row={'cell_line':target,'interactome':inter,'variant':a.variant,'target_time_h':h,'q':q,'reference':'source_mean_future_abs'}
                    row.update(transition_metrics(s0,st,sp_src)); summary.append(row)

    d=pd.DataFrame(summary)
    d.to_csv(out/'active_network_transition_accuracy.tsv',sep='\t',index=False)
    print(d.to_string(index=False))


if __name__=='__main__':main()
