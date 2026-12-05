"""Re-train direct heads by whole Re group, then pair in-fold and out-of-fold residuals."""
import json
import numpy as np
import pandas as pd
import torch
from common import load,legal,UNIT
from fit_state import device,load_split,probability
from state_data import pack,unpack
from spatial_state import Direct
from train_context import train
from context_net import ROOT

def make_folds(rows):
    files={}
    for r in rows:files.setdefault(r['file'].split('_')[0],set()).add(r['file'])
    sizes=[0]*3
    folds={}
    for re,names in sorted(files.items(),key=lambda kv:(-len(kv[1]),int(kv[0]))):
        fold=int(np.argmin(sizes))
        sizes[fold]+=len(names)
        folds.update({s:fold for s in names})
    return folds

def main():
    device()
    torch.backends.cudnn.allow_tf32=True
    a,b=[load_split(k) for k in ('fit','source_selection')]
    assignment=make_folds(a['rows'])
    (ROOT/'folds.json').write_text(json.dumps(assignment,sort_keys=True,indent=2)+'\n')
    tags=np.array([assignment[r['file']] for r in a['rows']])
    f,fv=a['f'].cuda(),b['f'].cuda()
    y=pack((a['y']-a['b']).cuda()/UNIT)
    yv=pack((b['y']-b['b']).cuda()/UNIT)
    wv=torch.tensor(probability(b['rows']),device='cuda',dtype=torch.float32)
    results={k:torch.zeros_like(a['b'],device='cuda') for k in ('infit','oof')}
    for fold in range(3):
        ids=np.flatnonzero(tags!=fold)
        # Only fitting groups contribute to feature normalization.
        mean=sum(f[ix].double().mean((0,1,2,3))*len(ix) for ix in np.array_split(ids,32))/len(ids)
        var=sum((f[ix].double()-mean).square().mean((0,1,2,3))*len(ix) for ix in np.array_split(ids,32))/len(ids)
        mean,scale=mean.float(),var.sqrt().float().clamp_min(.001)
        x,xv=(f-mean)/scale,(fv-mean)/scale
        torch.manual_seed(42)
        net=Direct().cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.0001)
        order=np.random.default_rng(42).choice(ids,(4000,12),p=probability([a['rows'][j] for j in ids]))
        best=float('inf')
        log=[]
        path=ROOT/f'direct_fold{fold}.pt'
        for j in range(4001):
            row=dict(step=j)
            if j%100==0:
                with torch.no_grad():
                    pred=torch.cat([net(block)[0] for block in xv.split(12)])
                    val=(wv@(pred-yv).square().mean((1,2,3,4))).item()*UNIT**2
                    row['val']=val
                    if val<best:
                        best=val
                        torch.save(dict(state=net.state_dict(),mean=mean,scale=scale,step=j,files=sorted({a['rows'][k]['file'] for k in ids})),path)
            if j<4000:
                for g in opt.param_groups:g['lr']=.0015 if j<400 else .00065 if j<800 else .00025
                ix=order[j]
                loss=(net(x[ix])[0]-y[ix]).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),2)
                opt.step()
                row['train']=loss.item()*UNIT**2
            log.append(row)
        net.load_state_dict(torch.load(path)['state'])
        pd.DataFrame(log).to_csv(ROOT/f'direct_fold{fold}_train.csv.gz',index=False)
        with torch.no_grad():
            for name,indices in [('oof',np.flatnonzero(tags==fold)),('infit',np.flatnonzero((tags+1)%3==fold))]:
                for ix in np.array_split(indices,max(1,len(indices)//12)):
                    results[name][ix]=a['b'][ix].cuda()+UNIT*unpack(net(x[ix])[0])
        print('fold',fold,len(ids),best,flush=True)
        del x,xv
    del f,fv,y,yv
    val=load('source_selection')
    va=val['z'].cuda(),val['e'].cuda(),probability(val['rows'])
    scores=[]
    for name,v in results.items():
        e=a['y'].cuda()-v
        tr=(legal(a['x'].cuda(),a['b'].cuda(),v),e,probability(a['rows']))
        for r,err in zip(a['rows'],e.square().mean((1,2,3,4)).cpu().numpy()):
            scores.append(dict(**r,source=name,fold=assignment[r['file']],mse=err))
        for arm in ('Lwide','G'):
            train(arm,name,42,1800,tr,va)
    pd.DataFrame(scores).to_csv(ROOT/'fold_residuals.csv.gz',index=False)
if __name__=='__main__':
    main()
