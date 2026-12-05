"""Score the high-resolution and new fixed-library controls without reading any unopened cohort."""
import argparse
import numpy as np
import pandas as pd
import torch
from combine_data import ROOT,device,file_hash,meta,expand_weights
from combine_fit import soft,xgb
from combine_score import PHASES,batches,metrics
from dense_combine import context,Dense,loader
from bank_twelve import AugmentedLibrary,full_or_subset

class Extended:
    def __init__(self,track):
        self.lib=AugmentedLibrary();self.heads={};self.trees={};self.dense12={};self.scalar=None
        if (ROOT/f'scalar_{track}.json').exists():
            from scalar_counter import Scalar
            self.scalar=Scalar.__new__(Scalar)
            import json
            self.scalar.arms=json.loads((ROOT/f'scalar_{track}.json').read_text())['arms']
        from weighted_twelve import DenseTwelve
        for i in (42,43,44):
            p=ROOT/f'weighted12_{track}_{i}.pt'
            if p.is_file():
                h=DenseTwelve().cuda().eval();h.load_state_dict(torch.load(p,map_location='cuda')['weights']);self.dense12[f'weighted12_{i}']=h
        for kind in (('orig','stress') if track=='matched' else ('multi',)):
            p=ROOT/f'dense_{kind}_42.pt'
            if p.is_file():
                head=Dense().cuda().eval();head.load_state_dict(torch.load(p,map_location='cuda')['weights']);self.heads['dense_'+kind]=head
        for path in sorted((ROOT/track).glob('combine_*[0-9].json')):
            name=path.stem.replace('combine_','')
            net=xgb.Booster(params={'nthread':2});net.load_model(str(path));net.set_param({'nthread':2});self.trees[name]=net

    @torch.inference_mode()
    def predict(self,x,b,v):
        arr,f,_=self.lib(x,b,v)
        z=meta(x,arr,f).cpu().numpy()
        out={k:arr[:,:,i] for k,i in [('BIV',10),('H',8),('empirical',9),('spectral_history',11),('native',6),('strong',7)]}
        for name,net in self.trees.items():
            k=int(name.lstrip('abcdefghijklmnopqrstuvwxyz'))
            a=full_or_subset(z,k);p=soft(net.inplace_predict(np.ascontiguousarray(a.reshape(-1,a.shape[-1])),predict_type='margin'))
            w=torch.from_numpy(p.reshape(*a.shape[:-1],k)).to(x.device)
            out[name]=(arr[:,:,:k]*expand_weights(w)).sum(2)
        if self.heads:
            inp=context(arr[:,:,:11],f)
            for name,net in self.heads.items():out[name]=net(inp,arr[:,:,:11])
        if self.dense12:
            inp=context(arr,f)
            for k,h in self.dense12.items():out[k]=h(inp,arr)
        if self.scalar:
            fields,_=self.scalar.from_issued(x,arr[:,:,10],arr[:,:,11]);out.update(fields)
        return arr,out

def selection_batches():
    for d,rs in loader('sim_validation'):
        rows=[dict(phase='sim_validation',split=r['domain'],origin=r['origin'],file=r['file'],group=r['group'],rate=r.get('rate',1),unique=True) for r in rs]
        yield d['x'],d['b'],d['v'],d['y'],rows,{}

@torch.inference_mode()
def score(phase,track):
    model=Extended(track);points=[];frames=[]
    itr=selection_batches() if phase=='sim_validation' else batches(phase)
    for x,b,v,y,rows,_ in itr:
        x,b,v,y=(q.cuda() for q in (x,b,v,y))
        arr,p=model.predict(x,b,v)
        errors=(arr-y[:,:,None]).square().mean((1,3,4,5));best=errors.argmin(1)
        p['oracle12_window']=arr[torch.arange(len(x),device=x.device),:,best]
        s,q=p['spectral_history'],p['BIV']
        d=q-s
        coef=((y-s)*d).flatten(1).sum(1)/d.square().flatten(1).sum(1).clamp_min(1e-25)
        p['oracle_s_q_convex']=s+coef.clamp(0,1)[:,None,None,None,None]*d
        for name,out in p.items():
            a,names,l=metrics(out,y,b,p['H'])
            for row,s,lead in zip(rows,a,l):
                points.append(dict(**row,arm=name,**dict(zip(names,s.tolist()))))
                frames.append(dict(**row,arm=name,**{f'f{i+1:02d}':v for i,v in enumerate(lead.tolist())}))
    prefix=ROOT/f'extended_{track}_{phase}'
    f=pd.DataFrame(points);f.to_csv(f'{prefix}_windows.csv.gz',index=False);pd.DataFrame(frames).to_csv(f'{prefix}_leads.csv.gz',index=False)
    for subset,fs in [('registered',f),('unique',f[f.unique])]:
        out=fs.groupby(['split','file','arm'])[list(names)].mean().groupby(['split','arm']).mean().reset_index()
        out.to_csv(f'{prefix}_{subset}.csv',index=False)
    print(phase,len(points),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('track',choices=['matched','multi']);ap.add_argument('roles',nargs='+',choices=[*PHASES,'sim_validation']);a=ap.parse_args();device()
    for role in a.roles:score(role,a.track)
