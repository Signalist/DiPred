"""Post-screen falsification, frozen K=32, same residual noise as primary."""
import torch
from common import load
from fit_state import device
from evaluate_v2 import Evaluator
from queries import ROOT
from transport import draw
from flow_null import load_null_flow

@torch.inference_mode()
def main():
    device()
    model=load_null_flow()
    scorer=Evaluator('base')
    for role in ('source_selection','development','historical'):
        data=load(role)
        for j in range(0,len(data['rows']),2):
            ix=slice(j,j+2)
            meta=[dict(split=role,**r) for r in data['rows'][ix]]
            z,e=data['z'][ix].cuda(),data['e'][ix].cuda()
            prior=scorer.priors['separable']
            s=prior.scale(z)
            source=prior.sample(s,64,torch.Generator(device='cuda').manual_seed(15004+j))[:32]
            samples=torch.cat([draw(model,z,s,b,4) for b in source.split(4)])
            scorer.ensemble(meta,'no_learned_condition',samples,e,[32])
        import pandas as pd
        for key,rows in [('queries',scorer.out),('fields',scorer.fields)]:
            pd.DataFrame(rows).to_csv(ROOT/f'null_{role}_{key}.csv.gz',index=False)
            rows.clear()
if __name__=='__main__':main()
