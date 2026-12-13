#!/usr/bin/env python3
"""Read-only postprocessing of the GCIT publication archive; no refitting."""
import argparse, hashlib, io, json, tarfile
from pathlib import Path
import numpy as np
import pandas as pd

MODES=['piecewise','source_trajectory']
TARGETS=['HCT116','LS174T','SW480']
BASE='results/fresh_evaluation_v2/'
KEY=['cell_line','target_time_h','q','task']
Q=[.1,.2,.25,.3,.5]
def require(ok,msg):
    if not ok: raise ValueError(msg)
def bh(p):
    a=np.asarray(p,float); out=np.full(a.shape,np.nan); mask=np.isfinite(a)
    x=a[mask]; order=np.argsort(x); v=x[order]*len(x)/np.arange(1,len(x)+1)
    inv=np.empty(len(x)); inv[order]=np.minimum(1,np.minimum.accumulate(v[::-1])[::-1])
    out[mask]=inv; return out
def same(a,b,msg):
    require(np.allclose(a,b,rtol=1e-9,atol=1e-10,equal_nan=True),msg)
def check_bh(d,keys,p,q):
    for _,g in d.groupby(keys):
        same(bh(g[p]),g[q],f'BH {p} {q}')
def grid(d,keys,levels):
    expected=pd.MultiIndex.from_product(levels,names=keys)
    actual=pd.MultiIndex.from_frame(d[keys])
    require(actual.is_unique and len(actual)==len(expected) and set(actual)==set(expected),f'grid {keys}')
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--archive',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args(); out=args.out
    require(not out.exists(),'Output directory already exists; choose a new one.')
    out.mkdir(parents=True)
    (out/'tables').mkdir(); (out/'supplementary').mkdir()
    # Do not extract arbitrary paths from tar archives.
    with tarfile.open(args.archive,'r:gz') as t:
        manifest=pd.read_csv(t.extractfile('results/final_release_qc/evaluation_file_manifest_v2.tsv'),sep='\t')
        gate=json.load(t.extractfile('results/final_release_qc/final_gate_v2.json'))
    require(gate['passed'] is True,'source gate failed')
    require(len(manifest)==110 and manifest.file.is_unique,'manifest count')
    lookup=manifest.set_index('file').to_dict('index')
    raw={}
    with tarfile.open(args.archive,'r|gz') as t:
        for m in t:
            if m.name not in lookup: continue
            require(m.isfile() and m.name not in raw,'invalid or duplicate tar member')
            b=t.extractfile(m).read(); e=lookup[m.name]
            require(len(b)==e['bytes'] and hashlib.sha256(b).hexdigest()==e['sha256'],f'hash {m.name}')
            raw[m.name]=b
    require(set(raw)==set(lookup),'archive incomplete')
    print('PASS 110 archive hashes')
    def read(n): return pd.read_csv(io.BytesIO(raw[n]),sep='\t',compression='gzip' if n.endswith('.gz') else None)
    def write(d,name,folder='tables'):
        d.to_csv(out/folder/(name+'.tsv'),sep='\t',index=False)
    def temporal(f):
        return pd.concat([read(BASE+'temporal/'+m+'/'+f).assign(mode=m) for m in MODES],ignore_index=True)
    def per_target(suffix):
        return pd.concat([read(BASE+f'temporal/{m}/{c}/{suffix}').assign(mode=m) for m in MODES for c in TARGETS],ignore_index=True)
    l=temporal('learnability_90.tsv'); a=temporal('added_value_90.tsv'); g=temporal('topology.tsv')
    levels=[MODES,TARGETS,[24,48,72],Q,['onset','transient']]
    grid(l,['mode']+KEY,levels); grid(a,['mode']+KEY,levels)
    grid(g,['mode']+KEY+['contrast'],levels+[['real>rewired','real>nograph','rewired>nograph']])
    check_bh(l,['mode','family'],'p','bh_q')
    check_bh(a,['mode','family'],'bootstrap_tail_p_one_sided','bh_q_all90')
    check_bh(a[a.primary_added_value_cell],['mode','family'],'bootstrap_tail_p_one_sided','bh_q_primary15')
    check_bh(g,['mode','family','contrast'],'p_exact_signflip','bh_q')
    c=read(BASE+'methods/matched_method_comparison.tsv')
    grid(c,KEY+['variant'],levels[1:]+[['real','rewired','nograph']])
    check_bh(c,['family','variant'],'p_two_sided','bh_q')
    seeds=per_target('topology/seed_union_metrics.tsv')
    grid(seeds,['mode']+KEY+['variant','seed'],levels+[['real','rewired','nograph'],list(range(12))])
    pairs=read(BASE+'methods/paired_seed_metrics.tsv')
    sk=KEY+['variant','seed']
    grid(pairs,sk,levels[1:]+[['real','rewired','nograph'],list(range(12))])
    for mode,col in [('piecewise','conditional_auroc_pw'),('source_trajectory','conditional_auroc_st')]:
        merged=pairs.merge(seeds[seeds['mode']==mode],on=sk,validate='one_to_one')
        same(merged[col],merged.conditional_auroc,'paired seed alignment')
    same(pairs.conditional_auroc_st-pairs.conditional_auroc_pw,pairs.difference_st_minus_pw,'seed differences')
    pk=KEY+['variant']
    calc=pairs.groupby(pk).difference_st_minus_pw.mean().rename('recomputed').reset_index()
    mc=c.merge(calc,on=pk,validate='one_to_one')
    same(mc.mean_paired_diff,mc.recomputed,'matched mean')
    panel=per_target('baselines/baseline_comparisons_long.tsv')
    require(len(panel)==1620 and not panel.duplicated(['mode']+KEY+['comparator']).any(),'baseline grid')
    best=panel.groupby(['mode']+KEY).baseline_auc.max().rename('recomputed_best').reset_index()
    aj=a.merge(best,on=['mode']+KEY,validate='one_to_one')
    same(aj.best_baseline_auc,aj.recomputed_best,'baseline maxima')
    same(a.gcit_auc-a.best_baseline_auc,a.difference_vs_observed_best,'baseline difference')
    al=a.merge(l,on=['mode']+KEY,validate='one_to_one')
    same(al.gcit_auc,al.conditional_auroc,'ensemble cAUC alignment')
    signs=2*((np.arange(4096)[:,None]>>np.arange(12))&1)-1
    def signflip(v,two_sided):
        v=np.asarray(v,float)
        if not np.isfinite(v).all(): return np.nan
        obs=v.sum(); null=signs@v
        if two_sided: obs=abs(obs); null=np.abs(null)
        return np.mean(null>=obs-1e-12)
    ppairs=[]
    for key,sub in pairs.groupby(pk):
        ppairs.append((*key,signflip(sub.sort_values('seed').difference_st_minus_pw,True)))
    pm=c.merge(pd.DataFrame(ppairs,columns=pk+['p_recomputed']),on=pk,validate='one_to_one')
    same(pm.p_two_sided,pm.p_recomputed,'matched exact tests')
    gt=[]
    for key,sub in seeds.groupby(['mode']+KEY):
        pv=sub.pivot(index='seed',columns='variant',values='conditional_auroc').sort_index()
        for contrast in ['real>rewired','real>nograph','rewired>nograph']:
            u,v=contrast.split('>'); delta=pv[u]-pv[v]
            gt.append((*key,contrast,delta.mean(),signflip(delta,False)))
    gk=['mode']+KEY+['contrast']
    gt=g.merge(pd.DataFrame(gt,columns=gk+['effect_recomputed','p_recomputed']),on=gk,validate='one_to_one')
    same(gt.p_exact_signflip,gt.p_recomputed,'topology exact tests')
    same(gt.mean_paired_seed_diff,gt.effect_recomputed,'topology effects')
    print('PASS 810 exact sign-flip tests')
    print('PASS evaluation grids, seed pairing, baseline maxima and BH corrections')
    for name,data in [('learnability',l),('added_value',a),('topology_contrasts',g),('matched_methods',c),('paired_seed_metrics',pairs),('seed_metrics',seeds),('baseline_comparisons',panel)]:
        write(data,name,'supplementary')
    # keep historical targets and development distinct in the main table
    summary=l.groupby(['mode','family','cell_line']).learnable.agg(supported_learnability='sum',learnability_cells='size').reset_index()
    av=a[a.primary_added_value_cell].groupby(['mode','family','cell_line']).beats_best_baseline_primary_fdr.agg(supported_added_value='sum',primary_cells='size').reset_index()
    primary=g[(g.target_time_h==72)&(g.task=='onset')]
    gg=primary.pivot_table(index=['mode','family','cell_line'],columns='contrast',values='supported',aggfunc='sum').reset_index()
    write(summary.merge(av).merge(gg),'context_claim_counts')
    write(l.groupby(['mode','family','cell_line','target_time_h','task']).conditional_auroc.agg(['mean','min','max','count']).reset_index(),'learnability_by_horizon')
    ap=a[a.primary_added_value_cell].copy()
    primary_methods=c[(c.target_time_h==72)&(c.task=='onset')&(c.variant=='real')].copy()
    pp=ap.pivot(index=KEY,columns='mode',values='gcit_auc').reset_index().rename(columns={'piecewise':'pw_ensemble_cauc','source_trajectory':'st_ensemble_cauc'})
    primary_methods=primary_methods.merge(pp,on=KEY,validate='one_to_one')
    primary_methods['favored_seed_test']=np.where((primary_methods.bh_q<=.05)&(primary_methods.mean_paired_diff>0),'ST',np.where((primary_methods.bh_q<=.05)&(primary_methods.mean_paired_diff<0),'PW','unresolved'))
    write(primary_methods,'primary_matched_methods')
    write(ap,'primary_baseline_comparisons')
    # Both calling rules, each context, each interval, all layer-level rows preserved.
    ge=per_target('evolution/gene_transition_accuracy.tsv')
    ee=per_target('evolution/edge_transition_accuracy.tsv')
    write(ge,'gene_transitions','supplementary'); write(ee,'edge_transitions','supplementary')
    metrics=['onset_f1','deactivation_f1','next_state_jaccard']
    for name,d in [('gene',ge),('edge',ee)]:
        keys=['mode','cell_line','variant','reference','activity_rule','from_h','to_h']
        if name=='edge': keys+=['interactome']
        sm=d.groupby(keys)[metrics].agg(['mean','count'])
        sm.columns=['_'.join(v) for v in sm.columns]
        write(sm.reset_index(),name+'_transition_summary')
    for typ in ['change','similarity']:
        records=[]
        for m in MODES:
            for target in TARGETS:
                for variant in ['real','rewired','nograph']:
                    records.append(read(BASE+f'temporal/{m}/{target}/horizon/horizon_{typ}_{target}_{variant}.tsv').assign(mode=m,scoring_variant=variant))
        write(pd.concat(records,ignore_index=True),'horizon_'+typ)
    ep=read(BASE+'endpoint/endpoint_metrics.tsv'); ed=read(BASE+'endpoint/endpoint_edges.tsv')
    require(len(ep)==27 and len(ed)==135,'endpoint rows')
    edge_avg=ed.groupby(['target','method']).active_edge_jaccard.mean().rename('equal_layer_edge_jaccard').reset_index()
    write(ep.merge(edge_avg,on=['target','method'],validate='one_to_one'),'endpoint_summary')
    write(ed,'endpoint_edges','supplementary')
    z=read('results/topological_excess_v1/topological_excess.tsv')
    k=['target','horizon','q','activity_rule','method','variant','layer']
    require(len(z)==3600 and not z.duplicated(k).any(),'topology rows')
    same(z.missed_edges+z.spurious_edges,z.observed_edge_error,'edge error')
    d=z.n_edges; f=z.false_negative_degree; p=z.false_positive_degree; co=z.common_degree
    same((co*f+f*(f-1)/2)/(2*d-1),z.expected_missed_cm,'CM missed')
    same((co*p+p*(p-1)/2)/(2*d-1),z.expected_spurious_cm,'CM spurious')
    same(z.expected_missed_cm+z.expected_spurious_cm,z.expected_edge_error_cm,'CM total')
    same((z.observed_edge_error-z.expected_edge_error_cm)/d,z.xi_cm,'Xi')
    require((z.observed_edge_error<=f+p).all(),'degree bound')
    z=z.assign(missed_fraction=z.missed_edges/d,spurious_fraction=z.spurious_edges/d)
    write(z,'topological_excess','supplementary')
    cols=['missed_fraction','spurious_fraction','observed_error_fraction','expected_error_fraction_cm','xi_cm']
    for name,keys in [('topological_excess_summary',['method','variant','activity_rule']),('topological_excess_by_layer',['target','method','variant','activity_rule','layer'])]:
        zz=z.groupby(keys)[cols].mean().reset_index().merge(z.groupby(keys).size().rename('n_settings').reset_index(),on=keys)
        write(zz,name)
    # Preserve every inventoried output with original paths and checksums as supplementary data.
    for n,b in raw.items():
        # manifest paths are expected to be relative evaluation paths only
        dest=Path(n); require(not dest.is_absolute() and '..' not in dest.parts,'unsafe manifest path')
        path=out/'supplementary'/'original'/dest
        path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(b)
    manifest.to_csv(out/'supplementary'/'source_manifest.tsv',sep='\t',index=False)
    report={'status':'PASS','verified_source_files':len(raw),'learnability_rows':len(l),'baseline_comparison_rows':len(panel),'topology_contrast_rows':len(g),'matched_method_rows':len(c),'exact_signflip_tests':len(c)+len(g),'seed_scores':len(seeds),'paired_seed_rows':len(pairs),'endpoint_rows':len(ep),'topological_excess_rows':len(z),'scope':'stored-output integrity and numerical consolidation; no raw prediction reconstruction or biological replication inference'}
    (out/'summary_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2)); print('PUBLICATION_SUMMARIES_PASS')
if __name__=='__main__': main()
