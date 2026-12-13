from __future__ import annotations
import hashlib, json, os, random
from pathlib import Path
import numpy as np
import torch


def set_seed(seed:int, deterministic:bool=True):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def sha256_bytes(b:bytes)->str: return hashlib.sha256(b).hexdigest()

def sha256_file(path)->str:
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()

def edge_hash(edge_index:np.ndarray)->str:
    e=np.asarray(edge_index,dtype=np.int64)
    if e.size==0: return sha256_bytes(b'')
    a=np.sort(e,axis=0); order=np.lexsort((a[1],a[0])); a=a[:,order]
    return sha256_bytes(a.tobytes())

def atomic_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True)+"\n")
    os.replace(tmp,path)
