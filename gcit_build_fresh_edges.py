#!/usr/bin/env python3
"""Build five GCIT scaffolds from verified fresh files; no expression outcomes read."""
import argparse, csv, gzip, hashlib, io, json, re, zipfile, math
from collections import defaultdict, Counter
from pathlib import Path
csv.field_size_limit(16 * 1024 * 1024)

FILES={'gtf':'mapping/gencode.v43.chr_patch_hapl_scaff.annotation.gtf.gz','hgnc':'mapping/hgnc_complete_set.txt','links':'interactomes/9606.protein.links.v12.0.txt.gz','aliases':'interactomes/9606.protein.aliases.v12.0.txt.gz','info':'interactomes/9606.protein.info.v12.0.txt.gz','hippie':'interactomes/hippie_v2_3.txt.gz','biogrid':'interactomes/BIOGRID-ORGANISM-4.4.240.tab3.zip','omni':'interactomes/omnipath_snapshot.tsv','intact':'interactomes/intact_snapshot.zip'}
POLICY={'STRING':'score >= 700; GTF ENSP first, curated STRING Entrez/Ensembl gene aliases fallback','HIPPIE':'score >= 0.73; Entrez','BioGRID':'physical; both taxids 9606; Entrez','OmniPath':'human omnipath snapshot; UniProt via approved HGNC; exclude unmapped complexes; check approved symbol conflicts','IntAct':'intact.txt only; both human proteins; negative=false; MI:0407 or MI:0915; PubMed and method annotation; exclude generic/inferred/prediction methods listed in code; no expansion exclusion; primary UniProt and explicit Ensembl gene xrefs must agree when both map'}
BAD_METHOD={'MI:0001','MI:0013','MI:0363','MI:0364','MI:0063','MI:0686'}
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stable(s):return re.sub(r'\.\d+(?=_PAR_Y$|$)','',s)
def add(d,k,v):
    if k and k!='-':d[k].add(v)
def union(d, keys):
    out=set()
    for k in keys:out.update(d.get(k,()))
    return out
def require(ok,msg):
    if not ok:raise ValueError(msg)
def rows(f, required):
    r=csv.reader(f,delimiter='\t',quoting=csv.QUOTE_NONE)
    h=next(r); h[0]=h[0].lstrip('#\ufeff'); require(len(h)==len(set(h)) and set(required)<=set(h),f'bad header: {h}')
    ix=[h.index(x) for x in required]
    for n,x in enumerate(r,2):
        require(len(x)==len(h),f'bad row width {n}: {len(x)} vs {len(h)}')
        yield [x[i] for i in ix]
def unique(s):return next(iter(s)) if len(s)==1 else None

def load_maps(gtf,hgnc,counts,out):
    ids=set()
    with open(counts) as f:
        r=csv.reader(f,delimiter='\t'); h=next(r);require(h[0]=='gene' and len(h)==25,'expected gene + 24 sample columns')
        for row in r:
            require(len(row)==25 and row[0] not in ids,'invalid counts row');ids.add(row[0])
    genes={}; proteins=defaultdict(set); st=defaultdict(set)
    attrs=re.compile(r'(\w+) "([^"]+)"')
    with gzip.open(gtf,'rt') as f:
        for line in f:
            if line.startswith('#'):continue
            x=line.rstrip('\n').split('\t');require(len(x)==9,'invalid GTF record')
            if x[2] not in ('gene','transcript','CDS'):continue
            a=dict(attrs.findall(x[8]));g=a['gene_id']
            if x[2]=='gene':
                require(g not in genes,'duplicate GTF gene ID');genes[g]=(a.get('gene_name',''),a.get('gene_type',''),x[0]);add(st,stable(g),g)
            if 'protein_id' in a:add(proteins,stable(a['protein_id']),g)
    require(ids<=genes.keys(),'expression IDs missing in GTF')
    maps={k:defaultdict(set) for k in ['entrez','uniprot','symbol','hgnc']}
    hqc=Counter()
    with open(hgnc,newline='') as f:
        r=csv.DictReader(f,delimiter='\t');require({'status','ensembl_gene_id','entrez_id','uniprot_ids','symbol','hgnc_id'}<=set(r.fieldnames),'HGNC columns missing')
        for x in r:
            if x['status']!='Approved':continue
            gs=union(st,[stable(v) for v in x['ensembl_gene_id'].split('|')]);hqc['approved_rows']+=1
            if len(gs)!=1:hqc['nonunique_or_unmapped_ensembl']+=1
            for k,c in [('entrez','entrez_id'),('uniprot','uniprot_ids'),('symbol','symbol'),('hgnc','hgnc_id')]:
                for v in x[c].split('|'):
                    if v:maps[k][v].update(gs)
    with open(out/'gene_annotation.tsv','w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(['gene','stable_gene_id','symbol','gene_type','chromosome'])
        for g in sorted(ids):w.writerow([g,stable(g),*genes[g]])
    print('ANNOTATION',len(ids),'expression IDs;',len(genes),'GTF IDs',flush=True)
    return ids,genes,st,proteins,maps,dict(hqc)

def main(data,counts,out):
    p={k:data/v for k,v in FILES.items()};report=data/'interactomes/download_sources.tsv'
    with report.open() as f:records=list(csv.DictReader(f,delimiter='\t'))
    hashes={}
    for k,v in p.items():
        h=sha(v); rr=[r for r in records if Path(r['file']).resolve()==v.resolve()];require(rr and {r['sha256'] for r in rr}=={h},f'provenance mismatch {v}');hashes[str(v)]=h
        if k=='omni':require(all('organisms=9606' in r['url'] and 'datasets=omnipath&' in r['url'] for r in rr),'unexpected OmniPath query')
    hashes[str(counts)]=sha(counts);hashes[str(report)]=sha(report)
    out.mkdir(parents=True,exist_ok=False)
    ids,genes,st,proteins,maps,hqc=load_maps(p['gtf'],p['hgnc'],counts,out)
    def gene_xref(x):return {x} if x in genes else st.get(stable(x),set())
    def up(x):
        # Exact accession first; isoforms only fall back to their parent accession.
        return maps['uniprot'].get(x,set()) or maps['uniprot'].get(re.sub(r'-\d+$','',x),set())
    def agree(a,b):return (a|b) if a and b else a or b
    def prot(x):return proteins.get(stable(x.removeprefix('9606.')),set())
    alias=defaultdict(set)
    with gzip.open(p['aliases'],'rt') as f:
        for pid,a,source in rows(f,['string_protein_id','alias','source']):
            if not pid.startswith('9606.'):continue
            if re.fullmatch(r'ENSG\d+(?:\.\d+)?(?:_PAR_Y)?',a) and any(s.startswith('Ensembl') for s in source.split()):alias[pid].update(gene_xref(a))
            elif a.isdigit() and 'Ensembl_HGNC_entrez_id' in source.split():alias[pid].update(maps['entrez'].get(a,()))
    summary={}; all_edges={}
    def build(name,iterable):
        stat=Counter();pairs=set();used=set();method_counts=Counter()
        with gzip.open(out/f'{name}_evidence.tsv.gz','wt',newline='') as f:
            w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(['gene_source','gene_target','raw_source','raw_target','evidence_json'])
            for reason,a,b,raw_a,raw_b,ev in iterable:
                stat['records']+=1
                if reason:stat[reason]+=1;continue
                if len(a)>1 or len(b)>1:stat['ambiguous_or_conflicting_mapping']+=1;continue
                if not a or not b:stat['unmapped']+=1;continue
                g,h=unique(a),unique(b)
                if g not in ids or h not in ids:stat['outside_expression_universe']+=1;continue
                if g==h:stat['self_loop']+=1;continue
                pair=tuple(sorted((g,h)));pairs.add(pair);used.update(pair);stat['retained_records']+=1
                if 'method' in ev:method_counts[ev['method']]+=1
                w.writerow([g,h,raw_a,raw_b,json.dumps(ev,sort_keys=True,ensure_ascii=False)])
        require(pairs,f'{name} produced zero edges')
        with open(out/f'{name}.tsv','w') as f:
            w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(['gene_a','gene_b']);w.writerows(sorted(pairs))
        require(stat['records']==sum(v for k,v in stat.items() if k!='records'),f'{name} QC accounting error')
        summary[name]={**stat,'unique_edges':len(pairs),'incident_genes':len(used),'duplicate_retained_records':stat['retained_records']-len(pairs),'method_counts':dict(method_counts)};all_edges[name]=pairs
        print(name,json.dumps({k:v for k,v in summary[name].items() if k!='method_counts'}),flush=True)
    def string():
        with gzip.open(p['links'],'rt') as f:
            require(f.readline().split()==['protein1','protein2','combined_score'],'STRING header mismatch')
            for line in f:
                a,b,s=line.split();v=int(s);require(0<=v<=1000,'STRING score invalid')
                why='below_score' if v<700 else ('nonhuman' if not (a.startswith('9606.') and b.startswith('9606.')) else '')
                yield why,prot(a) or alias.get(a,set()),prot(b) or alias.get(b,set()),a,b,{'score':v}
    def hippie():
        with gzip.open(p['hippie'],'rt') as f:
            for line in f:
                a,ea,b,eb,s,e=line.rstrip('\r\n').split('\t');v=float(s);require(math.isfinite(v) and 0<=v<=1,'HIPPIE score invalid')
                yield 'below_score' if v<.73 else '',maps['entrez'].get(ea,set()),maps['entrez'].get(eb,set()),ea,eb,{'score':v,'protein_a':a,'protein_b':b,'evidence':e}
    def bio():
        fields=['Entrez Gene Interactor A','Entrez Gene Interactor B','Organism ID Interactor A','Organism ID Interactor B','Experimental System Type','Experimental System','Publication Source','BioGRID Interaction ID']
        with zipfile.ZipFile(p['biogrid']) as z:
            name='BIOGRID-ORGANISM-Homo_sapiens-4.4.240.tab3.txt'
            with io.TextIOWrapper(z.open(name),encoding='utf-8') as f:
                for a,b,t1,t2,typ,m,pub,rid in rows(f,fields):
                    why='nonhuman' if (t1,t2)!=('9606','9606') else ('nonphysical' if typ!='physical' else '')
                    yield why,maps['entrez'].get(a,set()),maps['entrez'].get(b,set()),a,b,{'method':m,'publication':pub,'record':rid}
    def omni():
        fields=['source','target','source_genesymbol','target_genesymbol','is_directed','is_stimulation','is_inhibition','consensus_direction','consensus_stimulation','consensus_inhibition','sources','references']
        with open(p['omni']) as f:
            for a,b,sa,sb,*ev in rows(f,fields):
                ma,mb=up(a),up(b)
                # No symbol-only rescue for a nonprotein/unknown accession.
                if ma:ma=agree(ma,maps['symbol'].get(sa,set()))
                if mb:mb=agree(mb,maps['symbol'].get(sb,set()))
                yield '',ma,mb,a,b,dict(zip(fields[4:],ev))|{'source_symbol':sa,'target_symbol':sb}
    def tax(s):return set(re.findall(r'taxid:(-?\d+)',s))
    def mi(s):return set(re.findall(r'MI:\d{4}',s))
    def imap(primary,xrefs):
        ua=set()
        for v in re.findall(r'(?:^|\|)uniprotkb:([^|]+)',primary):ua.update(up(v))
        ga=set()
        for v in re.findall(r'ensembl:(ENSG\d+(?:\.\d+)?(?:_PAR_Y)?)(?=\(|\||$)',xrefs):ga.update(gene_xref(v))
        return agree(ua,ga)
    def intact():
        fields=['ID(s) interactor A','ID(s) interactor B','Taxid interactor A','Taxid interactor B','Type(s) interactor A','Type(s) interactor B','Negative','Interaction type(s)','Interaction detection method(s)','Publication Identifier(s)','Xref(s) interactor A','Xref(s) interactor B','Confidence value(s)','Expansion method(s)','Interaction identifier(s)','Source database(s)']
        with zipfile.ZipFile(p['intact']) as z:
            with io.TextIOWrapper(z.open('intact.txt'),encoding='utf-8') as f:
                for a,b,ta,tb,pa,pb,neg,typ,m,pub,xa,xb,score,exp,rid,db in rows(f,fields):
                    why=''
                    if tax(ta)!={'9606'} or tax(tb)!={'9606'}:why='nonhuman'
                    elif mi(pa)!={'MI:0326'} or mi(pb)!={'MI:0326'}:why='nonprotein'
                    elif neg.lower()!='false':why='negative_or_unknown'
                    elif not mi(typ) & {'MI:0407','MI:0915'}:why='other_interaction_type'
                    elif not mi(m) or mi(m)&BAD_METHOD or not re.search(r'pubmed:\d+',pub):why='insufficient_method_or_publication'
                    if why:yield why,set(),set(),a,b,{};continue
                    yield '',imap(a,xa),imap(b,xb),a,b,{'method':m,'type':typ,'publication':pub,'score':score,'expansion':exp,'record':rid,'source_database':db}
    for name,fn in [('STRING',string),('HIPPIE',hippie),('BioGRID',bio),('OmniPath',omni),('IntAct',intact)]:build(name,fn())
    overlaps={a:{b:{'shared':len(x&y),'jaccard':len(x&y)/len(x|y)} for b,y in all_edges.items()} for a,x in all_edges.items()}
    for path,h in hashes.items():require(sha(path)==h,f'input changed: {path}')
    result={'policies':POLICY,'hgnc_qc':hqc,'expression_genes':len(ids),'sources':hashes,'networks':summary,'overlap':overlaps,'output_hashes':{f.name:sha(f) for f in sorted(out.iterdir()) if f.is_file()}}
    (out/'graph_qc.json').write_text(json.dumps(result,indent=2)+'\n');(out/'GRAPH_BUILD_PASS').write_text(sha(out/'graph_qc.json')+'\n');print('GRAPH_BUILD_PASS',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--data',type=Path,required=True);a.add_argument('--counts',type=Path,required=True);a.add_argument('--out',type=Path,required=True);v=a.parse_args();main(v.data.resolve(),v.counts.resolve(),v.out.resolve())
