"""Fixed ordinary source physics readout with an added partial regression on branch contrast."""
import json
import numpy as np
import pandas as pd
import torch
from decoder_probe import ROOT,prep,groups,donor,high,prev
from fit_state import device,probability

def basis(d,ii,ci,kind):
    x,s,q,b,v,c=[d[k][ii if k!='c' else ci].float() for k in ('x','s','q','b','v','c')]
    if kind=='x':q=b=v=s
    m=x.mean(2,keepdim=True);last=x[:,:,-1:]
    lifts=lambda z:z.expand(-1,-1,20,-1,-1)
    lead=torch.linspace(-1,1,20,device=x.device)[None,None,:,None,None].expand(len(x),1,20,32,64)
    xhist=[lifts(x[:,:,j:j+1]-m) for j in (0,4,9,14,17,19)]
    phys=torch.cat([lifts(m),*xhist,s-m,q-m,v-b,b-m,high(s),high(q),q-prev(q,x),s-prev(s,x),lifts(last-x[:,:,-2:-1]),lead],1)
    cprev=torch.cat((c[:,:,:1],c[:,:,:-1]),2)
    extra=torch.cat((c,high(c),c-cprev,lifts(c.mean(2,keepdim=True))),1)
    err=(d['y'][ii]-q)
    return [z.permute(0,2,3,4,1).contiguous() for z in (phys,extra,err)],q

def stable(g,c,lam):
    scale=g.diagonal().clamp_min(1e-12).sqrt()
    h=g/scale[:,None]/scale[None,:]+torch.eye(len(g),device=g.device,dtype=torch.double)*lam
    return torch.linalg.solve(h,c/scale[:,None])/scale[:,None]

def fit(d,kind,rng):
    p=probability(d['rows']);sums=[0]*4;mb=[0]*4
    n=len(p);bank=groups(d['rows']);allidx=np.arange(n)
    donors=donor(bank,allidx,rng)
    for i in range(0,n,8):
        ids=allidx[i:i+8];w=torch.tensor(p[i:i+8],device='cuda',dtype=torch.double)
        for db,target in ((ids,sums),(donors[ids],mb)):
            (P,C,Y),_=basis(d,ids,db,kind);nchan=P.shape[-1]
            for band in range(4):
                blocks=[]
                for k in range(5):
                    lead=5*band+k;ox=(i+lead)%4;oy=(i//4+lead//4)%4
                    blocks.append(torch.cat((P[:,lead,ox::4,oy::4],C[:,lead,ox::4,oy::4],Y[:,lead,ox::4,oy::4]),-1).reshape(len(ids),128,-1))
                a=torch.cat(blocks,1).double()
                target[band]=target[band]+((a.transpose(1,2)@a)*w[:,None,None]).sum(0)/a.shape[1]
    co=[]
    for gg in (sums,mb):
        bands=[]
        for g in gg:
            p=slice(None,nchan);c=slice(nchan,-2);y=slice(-2,None)
            # Anchor physics fit remains exactly identical for both added feature conditions.
            W=stable(g[p,p],g[p,y],.01);Z=stable(g[p,p],g[p,c],.01)
            cg=g[c,c]-Z.T@g[p,c]-g[c,p]@Z+Z.T@g[p,p]@Z
            cy=g[c,y]-Z.T@g[p,y]-(g[c,p]-Z.T@g[p,p])@W
            B=stable(cg,cy,.01)
            bands.append(tuple(z.float() for z in (W,Z,B)))
        co.append(bands)
    return co

@torch.inference_mode()
def main():
    device();tr=prep('fit');va=prep('source_selection');out=[];frames=[];weights={}
    bank=groups(va['rows']);index=np.arange(len(va['rows']));wrong=donor(bank,index,np.random.default_rng(6721))
    for kind in ('x','q'):
        learned=fit(tr,kind,np.random.default_rng(58373));weights[kind]=[[[t.cpu() for t in v] for v in u] for u in learned]
        for i in range(0,len(index),5):
            ids=index[i:i+5]
            for use,ci,cc in [('paired',ids,learned[0]),('mismatch_retrain',wrong[ids],learned[1]),('mismatch_eval',wrong[ids],learned[0])]:
                (phys,extra,err),base=basis(va,ids,ci,kind)
                for mode in ('anchor','physics','additional'):
                    pe=[]
                    for j,(W,Z,B) in enumerate(cc):
                        sl=slice(j*5,(j+1)*5);p=phys[:,sl];c=extra[:,sl]
                        z=p@W
                        if mode=='anchor':z=z*0
                        if mode=='additional':z=z+(c-p@Z)@B
                        pe.append((err[:,sl]-z).square().mean((2,3,4)))
                    curve=torch.cat(pe,1).cpu().numpy()
                    for r,vals in zip([va['rows'][k] for k in ids],curve):
                        key=dict(**r,reference=kind,arm=use+'_'+mode)
                        out.append(dict(**key,mse=vals.mean(),first=vals[0],early=vals[:5].mean(),late=vals[-5:].mean()))
                        frames.extend(dict(**key,lead=k+1,mse=a) for k,a in enumerate(vals))
    torch.save(weights,ROOT/'decoder_partial_weights.pt')
    d=pd.DataFrame(out);d.to_csv(ROOT/'decoder_partial_windows.csv.gz',index=False);pd.DataFrame(frames).to_csv(ROOT/'decoder_partial_leads.csv.gz',index=False)
    tab=d.groupby(['reference','arm','file'])[['mse','first','early','late']].mean().groupby(['reference','arm']).mean()
    tab.to_csv(ROOT/'decoder_partial.csv');print((tab*1e6).round(3).to_string())
if __name__=='__main__':main()
