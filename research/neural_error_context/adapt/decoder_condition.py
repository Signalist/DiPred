"""Check whether decoder contrast helps beyond the physical b and v at the same S."""
import numpy as np
import pandas as pd
import torch
from decoder_probe import ROOT,device,prep,groups,donor,high,prev
import decoder_partial as partial

original_basis=partial.basis

def conditional_basis(data,ids,ci,kind):
    fields,baseline=original_basis(data,ids,ci,'x')
    x=data['x'][ids].float()
    extra=[]
    for field in (('b',) if kind=='S+b' else ('b','v')):
        z=data[field][ids].float()
        extra.extend((z-baseline,high(z),z-prev(z,x)))
    extra=torch.cat(extra,1).permute(0,2,3,4,1)
    fields[0]=torch.cat((fields[0],extra),-1)
    return fields,baseline

@torch.inference_mode()
def main():
    device();tr=prep('fit');va=prep('source_selection')
    partial.basis=conditional_basis;rows=[];idx=np.arange(len(va['rows']))
    gm=donor(groups(va['rows']),idx,np.random.default_rng(6721))
    weights={}
    for kind in ('S+b','S+b+v'):
        learned=partial.fit(tr,kind,np.random.default_rng(58373))
        weights[kind]=[[[v.cpu() for v in band] for band in mode] for mode in learned]
        for ii in np.array_split(idx,12):
            for name,ci,co in [('aligned',ii,learned[0]),('wrong',gm[ii],learned[1]),('wrong_eval',gm[ii],learned[0])]:
                (P,C,Y),s=conditional_basis(va,ii,ci,kind)
                a=[];b=[]
                for j,(W,Z,B) in enumerate(co):
                    sl=slice(j*5,j*5+5);p=P[:,sl];c=C[:,sl];y=Y[:,sl]
                    error=y-p@W;update=(c-p@Z)@B
                    a.append(error.square().mean((2,3,4)));b.append((error-update).square().mean((2,3,4)))
                aa=torch.cat(a,1).cpu().numpy();bb=torch.cat(b,1).cpu().numpy()
                for i,av,bv in zip(ii,aa,bb):
                    for k in range(20):rows.append(dict(**va['rows'][i],reference=kind,mode=name,lead=k+1,physical=av[k],additional=bv[k]))
    torch.save(weights,ROOT/'decoder_condition_weights.pt')
    df=pd.DataFrame(rows);df.to_csv(ROOT/'decoder_condition_leads.csv.gz',index=False)
    res=[];out=df.groupby(['reference','mode','file'])[['physical','additional']].mean()
    for (r,m),g in out.groupby(level=[0,1]):
        a=g.additional.to_numpy();b=g.physical.to_numpy()
        draw=np.random.default_rng(3370).integers(len(a),size=(10000,len(a)))
        lo,hi=np.quantile(100*(1-a[draw].mean(1)/b[draw].mean(1)),[.025,.975])
        res.append(dict(reference=r,mode=m,files=len(a),wins=(a<b).sum(),physical=b.mean(),additional=a.mean(),gain=100*(1-a.mean()/b.mean()),lo=lo,hi=hi))
    table=pd.DataFrame(res);table.to_csv(ROOT/'decoder_condition.csv',index=False);print(table.to_string(index=False))
if __name__=='__main__':main()
