#!/usr/bin/env python3
"""Verify manifests against the frozen standardized files; audit candidate GTF only."""
import argparse,csv,gzip,hashlib,json,re
from pathlib import Path
from collections import Counter,defaultdict
from decimal import Decimal

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def require(ok,msg):
 if not ok:raise ValueError(msg)
def read_tsv(p):
 with p.open(newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
def stable(g):return re.sub(r'\.\d+(?=_PAR_Y$|$)','',g)
def audit_gtf(p,ids):
 exact={}; bystable=defaultdict(set)
 with gzip.open(p,'rt') as f:
  for l in f:
   if l.startswith('#'):continue
   cols=l.rstrip('\n').split('\t')
   if len(cols)!=9 or cols[2]!='gene':continue
   a=dict(re.findall(r'(\w+) "([^"]*)";',cols[8]));g=a['gene_id']; info=(a['gene_name'],a.get('gene_type',''))
   require(g not in exact or exact[g]==info,f'conflicting GTF records {g}')
   exact[g]=info; bystable[stable(g)].add(g)
 require(bool(exact),'no gene features in GTF')
 sym=defaultdict(list)
 for g in ids & exact.keys():sym[exact[g][0]].append(g)
 missing=ids-exact.keys(); stable_only={g for g in missing if stable(g) in bystable}; ambiguous={g for g in stable_only if len(bystable[stable(g)])>1}
 return dict(gtf_sha256=sha(p),gtf_gene_ids=len(exact),input_genes=len(ids),exact_version_matches=len(ids & exact.keys()),stable_only_matches=len(stable_only),ambiguous_stable_matches=len(ambiguous),unmatched=len(missing-stable_only),duplicate_symbol_groups=sum(len(v)>1 for v in sym.values()),duplicate_symbol_examples={k:sorted(v) for k,v in sorted(sym.items()) if len(v)>1},unmatched_examples=sorted(missing-stable_only)[:30],stable_only_examples=sorted(stable_only)[:30])
def main():
 a=argparse.ArgumentParser();a.add_argument('--data',type=Path,required=True);a.add_argument('--manifests',type=Path,required=True);a.add_argument('--gtf',type=Path);a=a.parse_args(); d=a.data/'standardized_v3'; require((d/'FORMAT_PASS').is_file(),'missing FORMAT_PASS'); q=json.loads((d/'format_qc.json').read_text());require(not q['errors'] and len(q['files'])==7,'failed format QC'); r=read_tsv(a.manifests/'all_samples_provenance.tsv');require(len(r)==44,'44 samples required');
 for k in ('sample','gsm','biosample','sra_experiment'):require(len({x[k] for x in r})==44,f'duplicate {k}')
 # Verify the importer-specific manifests are faithful subsets.
 specs={'longitudinal_samples.tsv':[x for x in r if x['stage']=='temporal']};specs.update({f'endpoint_{l}_samples.tsv':[x for x in r if x['stage']=='endpoint' and x['cell_line']==l] for l in ('HCT116','LS174T','SW480','SW837')})
 for name,expected in specs.items():
  actual=read_tsv(a.manifests/name);require(len(actual)==len(expected) and all(all(x[k]==y[k] for k in x) for x,y in zip(actual,expected)),f'manifest disagreement: {name}')
 ids=None; allkeys=set()
 for e in q['files']:
  key=e['key'];allkeys.add(key); p=d/(key+'_counts.tsv'); rs=[x for x in r if x['stage']+'_'+x['cell_line']==key]; columns={x['count_column'] for x in rs};require(columns==set(e['library_sums']) and all(Path(x['file']).resolve()==p.resolve() and x['gene_column']=='source_id' and x['accession']==e['accession'] and x['sample']==x['count_column'] and x['library_sum']==e['library_sums'][x['count_column']] for x in rs),f'{key}: manifest disagreement');require(sha(p)==e['counts_sha256'],f'{key}: hash mismatch');require(sha(Path(e['source']))==e['source_sha256'],f'{key}: source hash mismatch')
  if key.startswith('endpoint'):require(sha(d/(key+'_deposited_de.tsv'))==e['deposited_de_sha256'],f'{key}: DE hash mismatch')
  with p.open(newline='') as f:
   rd=csv.DictReader(f,delimiter='\t');require(len(rd.fieldnames)==len(columns)+1 and set(rd.fieldnames)==columns|{'source_id'},f'{key}: header mismatch');g=set();tot={c:Decimal(0) for c in columns}; n=0
   for row in rd:
    n+=1; ident=row['source_id'];require(ident not in g and re.fullmatch(r'ENSG\d+(?:\.\d+)?(?:_PAR_Y)?',ident),f'{key}: invalid or duplicate ID {ident}');g.add(ident)
    for c in columns:
     v=Decimal(row[c]);require(v.is_finite() and v>=0,f'{key}: bad value');tot[c]+=v
  require(n==e['retained_rows'] and all(tot[c]==Decimal(e['library_sums'][c]) for c in columns),f'{key}: row/sum mismatch')
  if key.startswith('temporal'):
   if ids is None:ids=g
   else:require(ids==g,'temporal gene support differs')
  print('PASS',key,n,'genes',len(columns),'samples',flush=True)
 require(allkeys=={'temporal_HCT116','temporal_LS174T','temporal_SW480','endpoint_HCT116','endpoint_LS174T','endpoint_SW480','endpoint_SW837'},'unexpected dataset keys')
 print('METADATA_INPUT_PASS',flush=True)
 if a.gtf:
  report=audit_gtf(a.gtf,ids);print('ANNOTATION_AUDIT',json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
