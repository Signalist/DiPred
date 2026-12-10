"""Measure numerical changes from batch grouping separately from feature hooks."""
import json
import torch
from common import legal
from fit_state import device
from issue_field import FieldIssue
from state_data import LinearStageRelease,acquire,unpack
from transfer import ROOT,CACHE


@torch.inference_mode()
def main():
    device()
    record=json.loads((ROOT/'transfer_cache.json').read_text())['rows'][0]
    data=torch.load(CACHE/record['cache'],map_location='cuda')
    model=FieldIssue('regions')
    linear=LinearStageRelease()
    rows=[]
    for n in [1,2]:
        x=data['x'][:n].contiguous()
        for competitor in [None,linear]:
            b,f,_,_=acquire(model.native,x,competitor)
            v=b+.02*unpack(model.direct((f-model.norm['mean'])/model.norm['scale'])[0])
            z=legal(x,b,v)
            names=['native','features','strong','legal_features']
            deltas=[b-data['b'][:n],f-data['f'][:n],v-data['v'][:n],z-legal(x,data['b'][:n],data['v'][:n])]
            rows.append(dict(batch=n,linear_hook=competitor is not None,
                        max_abs={k:float(d.abs().max()) for k,d in zip(names,deltas)},
                        rms={k:float(d.square().mean().sqrt()) for k,d in zip(names,deltas)}))
    assert rows[2]['max_abs']==rows[3]['max_abs'] and max(rows[2]['max_abs'].values())==0
    (ROOT/'replay_batch.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':main()
