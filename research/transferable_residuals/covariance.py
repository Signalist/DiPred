"""Cross-fitted generalized least squares for the supervised location head."""
import argparse
import csv
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'mean'))
from mean_model import LocationShape
from mean.train import validation
from fit_state import device,probability
from fit_transport import prepare
from law import Law

ARMS=['biv','total','within','permuted']


def tiles(a):
    return a.reshape(len(a),40,4,8,8,8).permute(0,2,4,3,5,1).reshape(len(a),32,64,40)


def moment(rows):
    # shape windows, spatial bins, pixels, component x lead
    x=rows.permute(1,0,2,3).reshape(32,-1,40)
    return (x.transpose(1,2)@x)/x.shape[1]


def operators(fit):
    z,s,a,meta=fit
    files=np.array([r['file'] for r in meta]);groups=np.array([r['re'] for r in meta]);origins=np.array([r['origin'] for r in meta])
    statistics={'within':[],'total':[]};ids=[]
    for name in sorted(set(files)):
        idx=np.flatnonzero(files==name)
        h=tiles(a[idx]*s[idx]/(s[idx].square()+.01*.02**2).sqrt())
        statistics['total'].append(moment(h))
        # Disjoint consecutive pairs at separation >=40 avoid quadratic replication.
        order=idx[np.argsort(origins[idx])];ij=[];k=0
        while k+1<len(order):
            j=k+1
            while j<len(order) and origins[order[j]]-origins[order[k]]<40:j+=1
            if j==len(order):break
            ij.append([int(np.where(idx==order[k])[0][0]),int(np.where(idx==order[j])[0][0])]);k=j+1
        assert len(ij)>1
        ij=np.array(ij)
        statistics['within'].append(.5*moment(h[ij[:,0]]-h[ij[:,1]]))
        ids.append(groups[idx[0]])
    op={};conditions,ix=np.unique(groups,return_inverse=True)
    for name,lst in statistics.items():
        mats=torch.stack(lst);prec=[]
        for re in conditions:
            C=mats[np.array(ids)!=re].mean(0)
            norm=C.diagonal(dim1=-2,dim2=-1).clamp_min(1e-8).rsqrt()
            R=.65*C*norm[...,None]*norm[:,None,:]+.35*torch.eye(40,device='cuda')
            P=torch.linalg.inv(R)
            prec.append(P/(P.diagonal(dim1=-2,dim2=-1).mean(-1)[:,None,None]))
        op[name]=torch.stack(prec)
    perm=torch.tensor(np.random.default_rng(782).permutation(40),device='cuda')
    op['permuted']=op['within'][:,:,:,perm][:,:,perm,:]
    return torch.tensor(ix,device='cuda'),op


def train(seed,steps,arms):
    device();prior=Law('separable')
    fit=prepare('fit',prior);val=prepare('source_selection',prior)
    z,s,a,meta=fit; ids,op=operators(fit)
    for arm in arms:
        torch.manual_seed(seed);net=LocationShape('standard').cuda();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
        order=np.random.default_rng(seed).choice(len(z),(2400,8),p=probability(meta))
        best=float('inf');start=time.monotonic()
        with (ROOT/f'gls_{arm}_{seed}.csv').open('w') as f:
            wr=csv.writer(f);wr.writerow(['step','loss','gradient','source_ratio','seconds'])
            for k in range(steps+1):
                score=None
                if k%150==0 or k==steps:
                    score,physical,by=validation(net,val)
                    if score<best:
                        best=score
                        torch.save(dict(weights=net.state_dict(),step=k,Re=by,mse=physical),ROOT/f'gls_{arm}_{seed}_best.pt')
                if k==steps:
                    torch.save(dict(weights=net.state_dict(),step=k,Re=by,mse=physical),ROOT/f'gls_{arm}_{seed}_fixed.pt')
                    wr.writerow([k,None,None,score,time.monotonic()-start]);break
                ix=order[k];ss=s[ix];error=(net.location(z[ix],ss)-a[ix]*ss)/.02
                weight=((ss/.02).square()+.01).reciprocal()
                if arm=='biv':loss=(weight*error.square()).mean()/weight.mean()
                else:
                    normed=tiles(error*weight.sqrt())
                    loss=((normed@op[arm][ids[ix]])*normed).mean()/weight.mean()
                if k==1600:opt.param_groups[0]['lr']=.00025
                opt.zero_grad(set_to_none=True);loss.backward();g=torch.nn.utils.clip_grad_norm_(net.parameters(),2)
                opt.step();wr.writerow([k,float(loss.detach()),float(g),score,time.monotonic()-start])
                if score is not None:f.flush()
        print(arm,seed,best,flush=True)


def restore_gls(arm,seed=42,kind='fixed'):
    m=LocationShape('standard').cuda().eval()
    m.load_state_dict(torch.load(ROOT/f'gls_{arm}_{seed}_{kind}.pt',map_location='cuda')['weights'])
    return m


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);p.add_argument('--arms',nargs='+',default=ARMS);p.add_argument('--steps',type=int,default=2250)
    a=p.parse_args();train(a.seed,a.steps,a.arms)
