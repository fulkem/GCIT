#!/usr/bin/env python3
"""Prepare deposited GEO DE tables for endpoint_eval.py; no scoring or fitting."""
import argparse, csv, gzip, hashlib, json, re, tempfile
from pathlib import Path
from collections import defaultdict, Counter

CELLS = ('HCT116', 'LS174T', 'SW480', 'SW837')
FIELDS = ['source_id', 'baseMean', 'log2FoldChange', 'lfcSE', 'stat', 'pvalue', 'padj']
ID = re.compile(r'ENSG[0-9]+(?:\.[0-9]+)?(?:_PAR_Y)?\Z')

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def require(ok, msg):
    if not ok: raise ValueError(msg)

def stable(g):
    return re.sub(r'\.\d+(?=_PAR_Y$|$)', '', g)

def annotation(gtf):
    idx = defaultdict(set); full = set()
    with gzip.open(gtf, 'rt') as f:
        for line in f:
            if line.startswith('#'): continue
            a = line.rstrip('\n').split('\t')
            require(len(a)==9, 'Invalid GTF row')
            if a[2]!='gene': continue
            m = re.search(r'(?:^|;\s*)gene_id "([^"]+)"', a[8])
            require(m is not None, 'GTF gene missing gene_id')
            g = m[1]; require(g not in full, 'Duplicate GTF gene '+g)
            full.add(g); idx[stable(g)].add(g)
    return full, idx

def map_rows(src, full, idx, universe):
    candidates = []; rejected = []; seen = set()
    with src.open(newline='') as f:
        r = csv.DictReader(f, delimiter='\t')
        require(r.fieldnames == FIELDS, 'Unexpected endpoint header '+str(r.fieldnames))
        for row in r:
            g = row['source_id']
            require(None not in row and all(v is not None for v in row.values()), 'Invalid endpoint row width')
            require(ID.fullmatch(g) and g not in seen, 'Invalid/duplicate endpoint ID '+g)
            seen.add(g)
            if g in full: hits={g}; how='exact'
            else: hits=idx.get(stable(g),set()); how='unique_stable'
            if len(hits)!=1:
                rejected.append((g, 'ambiguous' if hits else 'unmapped')); continue
            target=next(iter(hits))
            if target not in universe:
                rejected.append((g,'outside_longitudinal_universe')); continue
            candidates.append((target,how,row))
    counts=Counter(g for g,_,_ in candidates); kept=[]; modes=Counter()
    for g,how,row in candidates:
        if counts[g]!=1:
            rejected.append((row['source_id'],'many_to_one_collision')); continue
        kept.append((g,row)); modes[how]+=1
    require(len(seen)==len(kept)+len(rejected), 'Endpoint row accounting failure')
    return kept,rejected,dict(modes)

def write_tsv(p, header, rows):
    with p.open('w',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n'); w.writerow(header); w.writerows(rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(); data=a.data.resolve(); out=a.out.resolve(); require(not out.exists(),'Output exists: '+str(out))
    std=data/'standardized_v3'; edges=data/'edges_fresh_v1'; gtf=data/'mapping/gencode.v43.chr_patch_hapl_scaff.annotation.gtf.gz'
    qc=std/'format_qc.json'; gqc=edges/'graph_qc.json'; ann=edges/'gene_annotation.tsv'
    q=json.loads(qc.read_text()); gq=json.loads(gqc.read_text()); require(not q['errors'] and (std/'FORMAT_PASS').is_file(),'Standardization not passed')
    require((edges/'GRAPH_BUILD_PASS').read_text().strip()==sha(gqc),'Graph QC stamp mismatch')
    require(sha(ann)==gq['output_hashes'][ann.name],'Gene annotation hash mismatch')
    require(sha(gtf)==gq['sources'][str(gtf)],'GENCODE hash mismatch')
    with ann.open(newline='') as f:
        genes=[x['gene'] for x in csv.DictReader(f,delimiter='\t')]
    universe=set(genes); require(len(genes)==len(universe)==62757,'Unexpected longitudinal gene universe')
    full,idx=annotation(gtf); require(universe<=full,'Annotation mismatch')
    records={x['key']:x for x in q['files']}; results={}; inputs={str(p):sha(p) for p in (gtf,ann,qc,gqc)}
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix='.endpoint_mapping_') as d:
        tmp=Path(d)/'ready'; tmp.mkdir()
        for cell in CELLS:
            key='endpoint_'+cell; src=std/(key+'_deposited_de.tsv'); rec=records[key]
            h=sha(src); require(h==rec['deposited_de_sha256'],'Endpoint source hash mismatch '+cell); inputs[str(src)]=h
            kept,rejected,modes=map_rows(src,full,idx,universe)
            require(len(kept)+len(rejected)==rec['retained_rows'],'Endpoint row count mismatch '+cell)
            require(kept,'No mapped endpoints '+cell)
            # Preserve all original DE fields, including literal NA. SW837 is descriptive only.
            write_tsv(tmp/(cell+'.tsv'), ['gene','cell_line']+FIELDS, ((g,cell,*(r[k] for k in FIELDS)) for g,r in sorted(kept,key=lambda x:x[0])))
            write_tsv(tmp/(cell+'_excluded.tsv'), ['source_id','reason'], sorted(rejected))
            results[cell]={'input_rows':len(kept)+len(rejected),'mapped':len(kept),'mapping_modes':modes,'excluded':dict(Counter(reason for _,reason in rejected)),'role':'descriptive_only' if cell=='SW837' else 'held_out_endpoint_evaluation'}
            print('PASS',cell,results[cell],flush=True)
        report={'policy':'Exact GENCODE ID or unique stable ID in full GTF; preserve PAR_Y suffix; exclude all many-to-one collisions; no count/statistic modifications','inputs':inputs,'cells':results,'output_hashes':{p.name:sha(p) for p in sorted(tmp.iterdir())}}
        rp=tmp/'endpoint_mapping_qc.json'; rp.write_text(json.dumps(report,indent=2)+'\n'); (tmp/'ENDPOINT_MAPPING_PASS').write_text(sha(rp)+'\n')
        tmp.rename(out)
    print('ENDPOINT_MAPPING_PASS')

if __name__=='__main__': main()
