"""Native member count nearest the measured latency of 32 transported members."""
import pandas as pd
import torch
from common import load
from fit_state import load_split,device
from queries import ROOT
from evaluate_v2 import Evaluator

@torch.inference_mode()
def main():
    device()
    scorer=Evaluator('native')
    for role in ('source_selection','development','historical'):
        raw=load_split(role)
        data=load(role)
        for j in range(0,len(data['rows']),2):
            ix=slice(j,j+2)
            meta=[dict(split=role,**r) for r in data['rows'][ix]]
            x,e,v=raw['x'][ix].cuda(),data['e'][ix].cuda(),data['base'][ix].cuda()
            native=scorer.native
            h=(x-native.mean)/native.std
            blocks=[(native.net.rollout(h.repeat(8,1,1,1,1),seed=200000+4*j+i,sign=1)*native.std+native.mean).reshape(8,*x.shape)-v for i in range(2)]
            scorer.ensemble(meta,'native',torch.cat(blocks),e,[16])
        pd.DataFrame(scorer.out).to_csv(ROOT/f'latency_{role}_queries.csv.gz',index=False)
        scorer.out.clear()
if __name__=='__main__':main()
