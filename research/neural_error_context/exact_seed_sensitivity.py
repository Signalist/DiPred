"""Secondary matched-seed convex forecast comparison with source-locked weights."""
import sys,json
from pathlib import Path
import pandas as pd
import torch
from dataset_v5 import ROOT,iterdata,file_hash
from fit_state import device
from physical_metrics import rows
sys.path.insert(0,str(ROOT/'combination'))
sys.path.insert(0,str(ROOT.parent/'transferable_residuals/reference/history_adapt'))
from exact_budget import ExactFast

@torch.inference_mode()
def run(role):
    device()
    for seed in (42,7,109):
        p=ROOT/'combination'/f'exact12_multi_{seed}.pt'
        k=json.loads((p.parent/f'exact12_multi_{seed}_lock.json').read_text());assert file_hash(p)==k['sha256']
    n=ExactFast((42,),(42,7,109));out=[]
    for raw,info in iterdata(role):
        x,b,v,y=[raw[k].cuda() for k in ('x','b','v','y')]
        ps=n(x,b,v,arms=['exact12_42','exact12_7','exact12_109'])
        for name,p in ps.items():out+=rows(info,name,p,y,v)
    pd.DataFrame(out).to_csv(ROOT/f'{role}_matched_exact_seeds.csv.gz',index=False)
if __name__=='__main__':run(sys.argv[1])
