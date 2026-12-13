#!/usr/bin/env python3
"""Strict format-only conversion for the six GCIT GEO accessions.
No gene mapping, normalization, count rounding, or endpoint model fitting.
"""
import argparse, csv, gzip, hashlib, json, re, sys
from pathlib import Path
from decimal import Decimal
import pandas as pd

FILES = [
 ('GSE249954','HCT116','GSE249954_All_Samples_Counts.csv.gz',';',True,1),
 ('GSE250117','LS174T','GSE250117_All_SamplesLS_Counts.csv.gz',';',True,1),
 ('GSE250118','SW480','GSE250118_All_SamplesSW_Counts.csv.gz',';',True,1),
 ('GSE254832','HCT116','GSE254832_HCTDeseq_counts.xlsx',None,False,2),
 ('GSE254833','LS174T','GSE254833_LSDeseq2_counts.csv.gz',';',False,2),
 ('GSE283752','SW480','GSE283752_SW480_SW480Deseq_counts.csv.gz',';',False,3),
 ('GSE283752','SW837','GSE283752_SW837_SW837Deseq_counts.csv.gz',',',False,3),
]
STATS=['baseMean','log2FoldChange','lfcSE','stat','pvalue','padj']
NUM=re.compile(r'[+-]?(?:[0-9]+(?:[.,][0-9]+)?|[.,][0-9]+)(?:[eE][+-]?[0-9]+)?\Z')
ID=re.compile(r'ENSG[0-9]+(?:\.[0-9]+)?(?:_PAR_Y)?\Z')
MISSING={'','NA','NaN','N/A','NULL'}

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def number(x, allow_missing=False, nonnegative=False, probability=False):
 x=str(x).strip()
 if allow_missing and x in MISSING:return 'NA'
 if not NUM.fullmatch(x):raise ValueError(f'invalid numeric token {x!r}')
 d=Decimal(x.replace(',','.'))
 if not d.is_finite() or (nonnegative and d<0) or (probability and not 0<=d<=1):raise ValueError(f'out-of-range numeric token {x!r}')
 return str(d)

def read(p,sep):
 if sep is None:
  with pd.ExcelFile(p) as book:
   if book.sheet_names!=['HCTDeseq_counts']:raise ValueError(f'unexpected sheets {book.sheet_names}')
   # header=None preserves duplicate/blank headers for explicit checks.
   x=pd.read_excel(book,sheet_name='HCTDeseq_counts',header=None,dtype=str,keep_default_na=False)
   return x.iloc[0].tolist(),x.iloc[1:].values.tolist()
 with gzip.open(p,'rt',encoding='utf-8-sig',newline='') as f:
  rd=csv.reader(f,delimiter=sep,strict=True); head=next(rd); rows=[]
  for r in rd:
   if len(r)!=len(head):raise ValueError(f'line {rd.line_num}: expected {len(head)} fields, got {len(r)}')
   rows.append(r)
 return head,rows

def convert(p,line,sep,temporal,reps):
 head,rows=read(p,sep);head=[str(x).strip() for x in head]
 if head[0] not in ('','Unnamed: 0'):raise ValueError(f'unexpected index column: {head[0]!r}')
 gene='gene_id' if temporal else 'Ensembl_ID'
 samples=([f'{line}_{c}_{t}h_1' for t in (12,24,48,72) for c in ('Control','siKRAS')] if temporal else [f'{line}_{c}_{i}' for c in ('Control','KRAS') for i in range(1,reps+1)])
 expected=[gene]+([] if temporal else STATS)+samples
 if len(head)!=len(expected)+1 or set(head[1:])!=set(expected):raise ValueError(f'unexpected headers {head!r}')
 pos={n:head.index(n) for n in expected};seen=set();counts=[];stats=[];blank=[];footers=[];issues=[];commas={n:0 for n in samples+([] if temporal else STATS)};fractional={n:0 for n in samples};totals={n:Decimal(0) for n in samples}
 for i,r in enumerate(rows,2):
  r=[str(v).strip() for v in r];g=r[pos[gene]]
  if temporal and all(r[pos[n]]=='' for n in expected):blank.append(i);continue
  # Only recognize these artifacts at the end of the table. Never discard
  # unidentified rows carrying nonzero counts or malformed numeric fields.
  if temporal and i >= len(rows) and g in (gene, *MISSING):
   payload=[r[pos[n]] for n in samples]
   if g==gene and payload==samples:
    footers.append(dict(line=i,reason='repeated_header',raw_row=r));continue
   # Verified GEO export: penultimate record has the RSEM field labels,
   # followed by a final record containing only NA in the biological fields.
   if g==gene and i==len(rows) and payload==['expected_count']*len(samples):
    last=[str(v).strip() for v in rows[-1]]
    if last[pos[gene]]=='NA' and all(last[pos[n]]=='NA' for n in samples):
     footers.append(dict(line=i,reason='rsem_expected_count_footer',raw_row=r));continue
   if g in MISSING:
    def missing_or_zero(x):
     return x in MISSING or (NUM.fullmatch(x) is not None and Decimal(x.replace(',','.'))==0)
    if all(missing_or_zero(x) for x in payload):
     footers.append(dict(line=i,reason='unidentified_no_nonzero_counts',raw_row=r));continue
   issues.append((i,g,'unrecognized footer; inspect raw fields',r));continue
  if not ID.fullmatch(g) or g in seen:
   issues.append((i,g,'gene identifier invalid or duplicate'));continue
  seen.add(g);converted={};valid=True
  for n in samples+([] if temporal else STATS):
   token=r[pos[n]]
   try:
    v=number(token,allow_missing=n in ('pvalue','padj','log2FoldChange','lfcSE','stat'),nonnegative=n in samples or n in ('baseMean','lfcSE'),probability=n in ('pvalue','padj'))
    converted[n]=v
   except ValueError as e:
    issues.append((i,g,n,str(e)));valid=False
  if not valid:continue
  for n,v in converted.items():
   commas[n]+=int(',' in r[pos[n]])
   if n in samples:
    d=Decimal(v);totals[n]+=d;fractional[n]+=int(d!=d.to_integral_value())
  counts.append([g]+[converted[n] for n in samples])
  if not temporal:stats.append([g]+[converted[n] for n in STATS])
 if issues:raise ValueError(f'{len(issues)} invalid cells/IDs; first 20: {issues[:20]!r}')
 if not counts or any(v<=0 for v in totals.values()):raise ValueError('empty counts or zero sample library')
 if temporal and len(blank)>1:raise ValueError(f'multiple blank export rows {blank}')
 if len(rows)!=len(counts)+len(blank)+len(footers):raise ValueError('row accounting mismatch')
 qc=dict(raw_rows=len(rows),retained_rows=len(counts),blank_export_rows=blank,excluded_footer_rows=footers,comma_tokens=commas,fractional_counts=fractional,library_sums={n:str(v) for n,v in totals.items()})
 return samples,counts,stats,qc

def write(p,head,rows):
 with p.open('w',encoding='utf-8',newline='') as f:
  w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(head);w.writerows(rows)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--geo',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 a.out.mkdir(parents=True,exist_ok=False);report=[];errors=[];temporal_ids={}
 for acc,line,name,sep,temp,reps in FILES:
  p=a.geo/acc/name;key=('temporal' if temp else 'endpoint')+'_'+line
  try:
   samples,counts,stats,qc=convert(p,line,sep,temp,reps)
   out=a.out/(key+'_counts.tsv');write(out,['source_id']+samples,counts)
   if temp:temporal_ids[line]={r[0] for r in counts}
   entry=dict(key=key,accession=acc,source=str(p.resolve()),source_sha256=sha(p),counts_sha256=sha(out),**qc)
   if not temp:
    ep=a.out/(key+'_deposited_de.tsv');write(ep,['source_id']+STATS,stats);entry['deposited_de_sha256']=sha(ep)
   report.append(entry);print('PASS',key,'rows',len(counts),'blank rows',qc['blank_export_rows'],'excluded footer rows',qc['excluded_footer_rows'],flush=True)
  except Exception as e:
   errors.append(dict(key=key,error=str(e)));print('FAIL',key,str(e),flush=True)
 if len(temporal_ids)==3 and any(v!=temporal_ids['HCT116'] for v in temporal_ids.values()):
  errors.append({'key':'temporal_gene_support','error':'versioned gene sets differ; resolve explicitly before import'});print('FAIL temporal gene support',flush=True)
 (a.out/'format_qc.json').write_text(json.dumps({'files':report,'errors':errors},indent=2)+'\n')
 if errors:raise SystemExit(1)
 (a.out/'FORMAT_PASS').write_text('Seven count files parsed; metadata and biological provenance still require validation.\n');print('FORMAT_PASS')
if __name__=='__main__':main()
