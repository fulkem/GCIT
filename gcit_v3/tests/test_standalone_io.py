import json
from pathlib import Path
import numpy as np, pandas as pd
from kras_gcit.data import load_prepared_scaffold, load_graph_full_universe

def test_standalone_loader(tmp_path:Path):
    d=tmp_path/'d'; d.mkdir(); pd.DataFrame({'node_index':[0,1,2],'node_name':['A','B','C']}).to_csv(d/'nodes.tsv',sep='\t',index=False)
    np.savez_compressed(d/'dataset.npz',static_edges=np.array([[0,1],[1,2]],dtype=np.int64)); (d/'meta.json').write_text(json.dumps({'num_nodes':3}))
    names,e,_=load_prepared_scaffold(d); assert names==['A','B','C']; assert e.shape==(2,2)
    rows=[{'cell_line':'HCT116','interactome':'STRING','path':str(d)}]; full,_=load_graph_full_universe(rows,'HCT116','STRING',['A','B','C','D']); assert np.array_equal(full,e)
