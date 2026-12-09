"""Post-evaluation replay of the flagged A origin and its matched gain-capped counterpart."""
import json
import numpy as np
import pandas as pd
import torch
from .core import Endpoints,OUT,PRIOR,read_window
from .diagnostics import load

@torch.no_grad()
def main():
    ep=Endpoints()
    rows=json.loads((PRIOR/'extra-identities.json').read_text())['cases']
    flagged=pd.read_csv(OUT/'failure-cases.csv')
    records=[]
    for (file,start),subset in flagged.groupby(['file','start']):
        index=next(i for i,v in enumerate(rows) if v['file']==file and v['start']==start)
        offset=index%6;group=rows[index-offset:index-offset+6]
        seq=[]
        for row in group:
            parts,_=read_window(row,[row['start']+j*40 for j in range(5)])
            seq.append(torch.cat(list(parts),1))
        uv=torch.stack(seq).cuda()
        for arm,d in subset.groupby('arm'):
            model,_=load(arm);initial=h=uv[:,:,:20].contiguous();r=torch.zeros_like(h)
            for j in range(9):
                b,s=ep.fields('corr',initial,h,j)
                p,fro,operator=model.field(h,r,b,s,j,details=True)
                bias=model.field(h,r,b,s,j,ablate=True)
                local=fro.reshape(len(h),-1)[offset]
                v=p[offset]
                stored_peak=d[d.block==j+1].peak.max()
                # Original score uses the inference entry, with the same physical batch.
                peak=float(v.abs().max())
                records.append(dict(arm=arm,file=file,start=start,block=j+1,peak=peak,original_peak=stored_peak,
                    field_gain_max=float(local.max()),field_gain_p99=float(torch.quantile(local,.99)),
                    sampled_operator_max=float(operator.reshape(len(h),-1)[offset].max()),
                    own_action_rms=float(r[offset].double().square().mean().sqrt()),
                    output_from_action_rms=float((p[offset]-bias[offset]).double().square().mean().sqrt()),
                    output_from_context_rms=float((bias[offset]-s[offset]).double().square().mean().sqrt())))
                h,r=p,p-b
    df=pd.DataFrame(records)
    assert np.allclose(df.peak,df.original_peak,rtol=1e-5,atol=1e-7)
    df.to_csv(OUT/'failure-gains.csv',index=False,float_format='%.10g')
if __name__=='__main__':main()
