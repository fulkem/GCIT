#!/usr/bin/env python3
"""Render traceable manuscript tables from the frozen publication summaries."""
import argparse, csv, hashlib, json, math
from pathlib import Path
import pandas as pd

TARGETS=['HCT116','LS174T','SW480']
MODES={'piecewise':'PW','source_trajectory':'ST'}
METHODS={'persistence':'Persistence','source_mean':'Source mean','observed_longitudinal_72h':'Observed 72 h','piecewise_real':'PW (REAL)','source_trajectory_real':'ST (REAL)'}
FILES=['context_claim_counts.tsv','primary_matched_methods.tsv','primary_baseline_comparisons.tsv','endpoint_summary.tsv','topological_excess_summary.tsv','horizon_change.tsv','gene_transition_summary.tsv','edge_transition_summary.tsv']
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def need(c,msg):
    if not c: raise ValueError(msg)
def compare_kras(actual, reference):
    # Compare every field; only the three continuous measurements may vary.
    def read(p):
        with p.open(newline='') as f:
            r=csv.DictReader(f, delimiter='\t'); rows=list(r)
            return r.fieldnames,rows
    cols,a=read(actual); refcols,b=read(reference)
    numeric={'control_cpm','siKRAS_cpm','log2_cpm_ratio'}
    need(cols==refcols and cols==['target','time_h','gene','control_cpm','siKRAS_cpm','log2_cpm_ratio','retained_in_fold'],'KRAS schema mismatch')
    need(len(a)==len(b)==12,'KRAS row count mismatch')
    diffs={c:0.0 for c in numeric}
    for i,(row,ref) in enumerate(zip(a,b),1):
        need(set(row)==set(ref)==set(cols),'KRAS malformed row '+str(i))
        for c in cols:
            if c not in numeric:
                need(row[c]==ref[c],f'KRAS row {i} {c}: nonnumeric mismatch')
            else:
                x,y=float(row[c]),float(ref[c])
                need(math.isfinite(x) and math.isfinite(y),f'KRAS nonfinite: row {i} {c}')
                need(math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-10),f'KRAS material mismatch: row {i} {c}: {x} vs {y}')
                diffs[c]=max(diffs[c],abs(x-y))
                if c=='log2_cpm_ratio': need(format(x,'.3f')==format(y,'.3f'),f'KRAS printed value changed: row {i}')
        x,y,z=(float(row[c]) for c in ['control_cpm','siKRAS_cpm','log2_cpm_ratio'])
        need(x>=0 and y>=0 and math.isclose(math.log2(y+1)-math.log2(x+1),z,rel_tol=1e-12,abs_tol=1e-10),f'KRAS ratio identity failed: row {i}')
    return diffs

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--publication',type=Path,required=True); ap.add_argument('--direction',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); a=ap.parse_args()
    need(not a.out.exists(), 'Output exists: choose a new directory')
    sources={f:a.publication/'tables'/f for f in FILES}; sources['summary_audit.json']=a.publication/'summary_audit.json'; sources['direction_audit.json']=a.direction/'direction_audit.json'; sources['kras_observed_response.tsv']=a.direction/'kras_observed_response.tsv'
    expected=json.loads(Path(__file__).with_name('source_hashes.json').read_text())
    actual_hashes={name:sha(p) for name,p in sources.items()}
    source_checks={}
    for name,p in sources.items():
        exact=actual_hashes[name]==expected[name]
        record={'reference_sha256':expected[name],'actual_sha256':actual_hashes[name],'comparison':'byte_identical' if exact else 'pending'}
        if not exact:
            need(name=='kras_observed_response.tsv',f'Frozen source mismatch: {p}')
            ref=Path(__file__).with_name('reference_kras_observed_response.tsv')
            need(sha(ref)==expected[name],'Bundled KRAS reference hash mismatch')
            record['max_absolute_difference']=compare_kras(p,ref)
            record['comparison']='numeric_equivalence'
            print('PASS KRAS numeric equivalence',record['max_absolute_difference'],flush=True)
        source_checks[name]=record
    print('PASS all 11 source identity/equivalence checks',flush=True)
    for name in ['summary_audit.json','direction_audit.json']: need(json.loads(sources[name].read_text())['status']=='PASS',name)
    d={f:pd.read_csv(sources[f],sep='\t') for f in FILES+['kras_observed_response.tsv']}
    ledger=[]; macros=[]; used=set()
    def val(file,row,col,key,fmt='.4f',scale=1):
        need(key not in used,'Duplicate claim '+key); used.add(key)
        v=float(row[col]); need(math.isfinite(v),'Nonfinite '+key)
        display=format(v*scale,fmt)
        ledger.append(dict(key=key,source=file,sha256=actual_hashes[file],data_row=int(row.name)+1,column=col,raw_value=str(row[col]),scale=scale,format=fmt,printed=display))
        macros.append(r'\expandafter\def\csname GCIT@'+key+r'\endcsname{'+display+'}')
        return r'\GCITnum{'+key+'}'
    def select(f,**kwargs):
        x=d[f]
        for k,v in kwargs.items(): x=x[x[k]==v]
        need(len(x)==1,f'{f}: {kwargs} yielded {len(x)} rows'); return x.iloc[0]
    def table(name,caption,header,rows,align):
        content='\n'.join([r'\begin{table}[t]',r'\centering\small',r'\caption{'+caption+'}\\label{tab:'+name+'}',r'\begin{tabular}{'+align+'}',r'\toprule',' & '.join(header)+r'\\',r'\midrule',*[' & '.join(r)+r'\\' for r in rows],r'\bottomrule',r'\end{tabular}',r'\end{table}',''])
        (a.out/(name+'.tex')).write_text(content)
    a.out.mkdir(parents=True)
    f='context_claim_counts.tsv'; need(len(d[f])==6,'claim grid'); rows=[]
    for t in TARGETS:
        for mode,short in MODES.items():
            r=select(f,cell_line=t,mode=mode); base=t+'-'+short+'-'; cells=[t+(' (dev.)' if t=='HCT116' else ''),short]
            for col,den in [('supported_learnability','learnability_cells'),('supported_added_value','primary_cells'),('real>rewired','primary_cells'),('real>nograph','primary_cells')]:
                cells.append(val(f,r,col,base+col.replace('>','-gt-'),'.0f')+'/'+str(int(r[den])))
            rows.append(cells)
    table('gcit_claim_counts','Supported conditional discrimination across 30 cells per context and method, and primary 72 h onset comparisons across five thresholds. HCT116 is the development context; LS174T and SW480 are historical targets. Counts are descriptive, not independent biological replications.',['Context','Model','Learnability','Added value','REAL $>$ REWIRED','REAL $>$ NOGRAPH'],rows,'llrrrr')
    f='primary_matched_methods.tsv'; need(len(d[f])==15,'primary matched grid'); rows=[]
    for t in TARGETS:
        for q in [.1,.2,.25,.3,.5]:
            r=select(f,cell_line=t,q=q); b=t+'-'+str(q)+'-'; cells=[t,f'{q:.2f}']
            for c in ['pw_ensemble_cauc','st_ensemble_cauc','mean_paired_diff','bh_q']: cells.append(val(f,r,c,b+c))
            cells.append(str(r['favored_seed_test']).replace('unresolved','--')); rows.append(cells)
    table('gcit_primary_methods','REAL 72 h onset. Ensemble cAUC is calculated on averaged predictions; paired ST--PW differences and BH-adjusted $p$-values come from matched seed tests. The two estimands need not agree.',['Context','$q$','PW cAUC','ST cAUC','ST--PW','Adj. $p$','Favours'],rows,'lrrrrrl')
    f='primary_baseline_comparisons.tsv'; need(len(d[f])==30,'primary baseline grid'); rows=[]
    for t in TARGETS:
        for mode,short in MODES.items():
            for q in [.1,.2,.25,.3,.5]:
                r=select(f,cell_line=t,mode=mode,q=q); b=t+'-'+short+'-'+str(q)+'-'; cells=[t,short,f'{q:.2f}',{'source_mean_future_abs':'Source mean','ridge_source_features':'Ridge','source_mean_innovation':'Source innovation','source_event_rate':'Source event rate','log_cpm12':'Early expression','degree_sum':'Degree sum','signed_z12':'Signed origin','abs_z12_sanity':'Origin magnitude','real_neighbor_mean_abs_z12':'Neighbour mean'}[r.best_baseline]]
                for c in ['difference_vs_observed_best','bootstrap_diff_vs_bestpanel_ci_low','bootstrap_diff_vs_bestpanel_ci_high','bh_q_primary15']: cells.append(val(f,r,c,b+c,'.3f' if c!='bh_q_primary15' else '.4f'))
                rows.append(cells)
    table('gcit_primary_baselines','Primary 72 h onset added value against the strongest comparator; paired stratified gene bootstrap intervals and primary-family BH-adjusted tail probabilities. Intervals do not measure independent biological replication.',['Context','Model','$q$','Best comparator',r'$\Delta$','CI low','CI high','Adj. $p$'],rows,'llrlrrrr')
    f='endpoint_summary.tsv'; need(len(d[f])==27,'endpoint grid'); rows=[]
    for t in TARGETS:
        for meth,label in METHODS.items():
            r=select(f,target=t,method=meth); b=t+'-'+meth+'-'; cells=[t,label]
            for c in ['spearman_abs_lfc','auroc','auprc','top10_gene_jaccard','equal_layer_edge_jaccard']: cells.append(val(f,r,c,b+c))
            rows.append(cells)
    table('gcit_endpoint','Replicated 72 h endpoint concordance. AP denotes average precision (stored as auprc); observed 72 h is an observed-data reference, not a forecast. All comparisons use common eligible genes within each context.',['Context','Predictor','$\\rho$','AUROC','AP','Gene J','Edge J'],rows,'llrrrrr')
    f='topological_excess_summary.tsv'; rows=[]
    for rule in ['fixed_threshold','source_prevalence_topk']:
        for meth,var,label in [('persistence_12h','reference','Persistence'),('source_mean_future_abs','reference','Source mean'),('piecewise','real','PW'),('source_trajectory','real','ST')]:
            r=select(f,activity_rule=rule,method=meth,variant=var); need(int(r.n_settings)==225,'topology settings'); b=rule+'-'+meth+'-'; cells=['Fixed' if rule=='fixed_threshold' else 'Top-$k$',label]
            for c in ['missed_fraction','spurious_fraction','observed_error_fraction','expected_error_fraction_cm','xi_cm']: cells.append(val(f,r,c,b+c,'.3f',100))
            rows.append(cells)
    table('gcit_edge_errors','Equal-weight mean across 225 context--horizon--threshold--layer settings per predictor and rule. Error fractions are percentages of all scaffold edges; $\\Xi$ is in percentage points. Configuration-model expectation is descriptive.',['Rule','Predictor','Missed','Spurious','Total','CM','$\\Xi$'],rows,'llrrrrr')
    f='horizon_change.tsv'; rows=[]
    for t in TARGETS:
        for mode,short in MODES.items():
            cells=[t,short]
            for pair in ['24-48','48-72','24-72']:
                r=select(f,cell_line=t,mode=mode,scoring_variant='real',series='real',pair=pair)
                cells.append(val(f,r,'spearman_with_observed_change',t+'-'+short+'-'+pair+'-rho'))
            rows.append(cells)
    table('gcit_horizon_change','Spearman correlation of predicted and observed changes in response magnitude for REAL models.',['Context','Model','24--48 h','48--72 h','24--72 h'],rows,'llrrr')
    f='kras_observed_response.tsv'; rows=[]
    for t in TARGETS:
        cells=[t]
        for h in [12,24,48,72]: cells.append(val(f,select(f,target=t,time_h=h),'log2_cpm_ratio',t+'-'+str(h)+'-KRAS','.3f'))
        rows.append(cells)
    table('gcit_kras_qc','Observed KRAS log$_2$ CPM ratios (siKRAS minus control); these are not model predictions.',['Context','12 h','24 h','48 h','72 h'],rows,'lrrrr')
    (a.out/'numbers.tex').write_text(r'\newcommand{\GCITnum}[1]{\csname GCIT@#1\endcsname}'+'\n'+'\n'.join(macros)+'\n')
    with (a.out/'claim_ledger.tsv').open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=list(ledger[0]),delimiter='\t'); w.writeheader(); w.writerows(ledger)
    # Read back generated numbers and verify exact displayed rounding for every source cell.
    for entry in ledger:
        row=d[entry['source']].iloc[entry['data_row']-1]; need(format(float(row[entry['column']])*entry['scale'],entry['format'])==entry['printed'],entry['key'])
    (a.out/'number_audit.json').write_text(json.dumps({'status':'PASS','numeric_cells':len(ledger),'source_files':len(sources),'source_checks':source_checks,'scope':'Frozen-summary identity and rendered cell provenance; no automated validation of arbitrary manuscript prose'},indent=2)+'\n')
    print(f'MANUSCRIPT_NUMBERS_PASS {len(ledger)} numeric cells')
if __name__=='__main__': main()
