#!/usr/bin/env python3
"""Read-only mapping audit of frozen GCIT OmniPath and IntAct sources."""
import argparse
import hashlib
import importlib.util
import io
import json
import re
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

PRIMARY = {f'chr{i}' for i in range(1,23)} | {'chrX','chrY','chrM'}

def ambiguity(u, g):
    if len(u | g) <= 1:
        return 'not_ambiguous'
    if len(u) == 1 and len(g) == 1:
        return 'discordant_singletons'
    if len(u) > 1 and len(g) > 1:
        return 'both_sources_multimapped'
    if len(u) > 1:
        return 'uniprot_multimapped'
    return 'ensembl_xrefs_multimapped'

def locus_pattern(s, genes):
    cs = {genes[x][2] for x in s}
    if cs <= PRIMARY:
        return 'primary_only'
    if cs & PRIMARY:
        return 'primary_and_nonprimary'
    return 'nonprimary_only'

def record_category(a,b,ids):
    if len(a)>1 or len(b)>1: return 'ambiguous_or_conflicting_mapping'
    if not a or not b: return 'unmapped'
    g,h = next(iter(a)),next(iter(b))
    if g not in ids or h not in ids: return 'outside_expression_universe'
    if g==h: return 'self_loop'
    return 'retained_records'

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',required=True,type=Path)
    ap.add_argument('--builder',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    a=ap.parse_args(); data=a.data.resolve()
    if a.out.exists(): raise SystemExit('Refusing to overwrite existing diagnostic output')
    spec=importlib.util.spec_from_file_location('frozen_builder',a.builder)
    b=importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
    qcpath=data/'edges_fresh_v1/graph_qc.json'
    if (qcpath.parent/'GRAPH_BUILD_PASS').read_text().strip()!=b.sha(qcpath):
        raise ValueError('Graph QC stamp mismatch')
    qc=json.loads(qcpath.read_text())
    paths={k:data/b.FILES[k] for k in ['gtf','hgnc','omni','intact']}
    counts=data/'imported/longitudinal_counts.tsv'
    for p in [*paths.values(),counts]:
        if qc['sources'].get(str(p))!=b.sha(p):
            raise ValueError(f'Frozen source hash mismatch: {p}')
        print('SOURCE_PASS',p.name,flush=True)
    # load_maps writes an annotation TSV; direct it to disposable scratch, never the graph directory.
    with tempfile.TemporaryDirectory(prefix='gcit_map_audit_') as tmp:
        ids,genes,st,_,maps,_=b.load_maps(paths['gtf'],paths['hgnc'],counts,Path(tmp))
        if b.sha(Path(tmp)/'gene_annotation.tsv')!=qc['output_hashes']['gene_annotation.tsv']:
            raise ValueError('Reconstructed gene mapping differs from frozen annotation')
    def up(x):
        return maps['uniprot'].get(x,set()) or maps['uniprot'].get(re.sub(r'-\d+$','',x),set())
    def gx(x):
        return {x} if x in genes else st.get(b.stable(x),set())
    def parts(primary,xrefs):
        u=set(); g=set()
        for v in re.findall(r'(?:^|\|)uniprotkb:([^|]+)',primary): u.update(up(v))
        for v in re.findall(r'ensembl:(ENSG\d+(?:\.\d+)?(?:_PAR_Y)?)(?=\(|\||$)',xrefs): g.update(gx(v))
        return u,g
    omni=Counter(); complexes=Counter(); endpoint=Counter()
    with paths['omni'].open() as f:
        for x,y,sx,sy in b.rows(f,['source','target','source_genesymbol','target_genesymbol']):
            ma,mb=up(x),up(y)
            if ma: ma=ma|maps['symbol'].get(sx,set())
            if mb: mb=mb|maps['symbol'].get(sy,set())
            key=record_category(ma,mb,ids); omni[key]+=1
            n=int(x.startswith('COMPLEX:'))+int(y.startswith('COMPLEX:'))
            complexes[(key,n)]+=1
            for v,m in [(x,ma),(y,mb)]:
                endpoint['complex' if v.startswith('COMPLEX:') else ('unmapped_noncomplex' if not m else ('ambiguous_noncomplex' if len(m)>1 else 'unique_noncomplex'))]+=1
    print('OMNIPATH',dict(omni),flush=True)
    intact=Counter(); ambiguity_types=Counter(); loci=Counter(); ambig_records_loci=Counter(); examples=defaultdict(list)
    fields=['ID(s) interactor A','ID(s) interactor B','Taxid interactor A','Taxid interactor B','Type(s) interactor A','Type(s) interactor B','Negative','Interaction type(s)','Interaction detection method(s)','Publication Identifier(s)','Xref(s) interactor A','Xref(s) interactor B']
    tax=lambda s:set(re.findall(r'taxid:(-?\d+)',s))
    mi=lambda s:set(re.findall(r'MI:\d{4}',s))
    with zipfile.ZipFile(paths['intact']) as z, io.TextIOWrapper(z.open('intact.txt'),encoding='utf-8') as f:
        for i,(x,y,ta,tb,pa,pb,neg,typ,m,pub,xa,xb) in enumerate(b.rows(f,fields),1):
            if i%250000==0: print('INTACT_RECORDS_SCANNED',i,flush=True)
            if tax(ta)!={'9606'} or tax(tb)!={'9606'}: key='nonhuman'
            elif mi(pa)!={'MI:0326'} or mi(pb)!={'MI:0326'}: key='nonprotein'
            elif neg.lower()!='false': key='negative_or_unknown'
            elif not mi(typ)&{'MI:0407','MI:0915'}: key='other_interaction_type'
            elif not mi(m) or mi(m)&b.BAD_METHOD or not re.search(r'pubmed:\d+',pub): key='insufficient_method_or_publication'
            else:
                u,g=parts(x,xa); v,h=parts(y,xb)
                key=record_category(u|g,v|h,ids)
                if key=='ambiguous_or_conflicting_mapping':
                    patterns=[]
                    for raw,p,q in [(x,u,g),(y,v,h)]:
                        if len(p|q)<=1: continue
                        reason=ambiguity(p,q); loc=locus_pattern(p|q,genes)
                        ambiguity_types[reason]+=1; loci[loc]+=1; patterns.append(loc)
                        if len(examples[reason])<5:
                            examples[reason].append({'raw_primary':raw,'uniprot_genes':sorted(p),'ensembl_genes':sorted(q),'contigs':{j:genes[j][2] for j in sorted(p|q)}})
                    ambig_records_loci['any_primary_and_nonprimary' if 'primary_and_nonprimary' in patterns else 'any_nonprimary_only' if 'nonprimary_only' in patterns else 'primary_only']+=1
            intact[key]+=1
    print('INTACT',dict(intact),flush=True)
    ignored={'records','unique_edges','incident_genes','duplicate_retained_records','method_counts'}
    for name,actual in [('OmniPath',omni),('IntAct',intact)]:
        expected={k:v for k,v in qc['networks'][name].items() if k not in ignored and v!=0}
        if dict(actual)!=expected or sum(actual.values())!=qc['networks'][name]['records']:
            raise ValueError(f'{name} diagnostic does not reproduce frozen graph QC: {dict(actual)} vs {expected}')
        print('QC_RECONCILED',name,flush=True)
    result={'builder_sha256':b.sha(a.builder),'frozen_graph_qc_sha256':b.sha(qcpath),'omnipath_record_categories':dict(omni),'omnipath_complex_endpoints_by_record_category':{f'{k}|{n}_complex_endpoints':v for (k,n),v in complexes.items()},'omnipath_endpoint_categories':dict(endpoint),'intact_record_categories':dict(intact),'intact_ambiguous_endpoint_reasons':dict(ambiguity_types),'intact_ambiguous_endpoint_locus_patterns':dict(loci),'intact_ambiguous_record_locus_patterns':dict(ambig_records_loci),'intact_examples':dict(examples),'note':'Contig patterns are descriptive, not proof of the cause of ambiguity. Endpoint counts can exceed record counts.'}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
    print('MAPPING_DIAGNOSTICS_PASS',a.out,flush=True)
if __name__=='__main__': main()
