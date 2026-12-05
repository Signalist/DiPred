import hashlib,time
import numpy as np
import torch
from .core import *
from .model import *

LAM=.1
GRID=(.01,.1,1.,10.)


def net(arm,rank):
    return (OutputLinear(True) if arm=='cosa' else Response(rank)).to(w.DEVICE)


def loc(arm,rank,seed):
    return OUT/'fits'/f'{arm}-{rank}'/str(seed)


def restore(arm,rank,seed):
    m=net(arm,rank);p=loc(arm,rank,seed);r=w.read_json(p/'fit.json')
    assert w.digest(p/'best.pt')==r['sha'];m.load_state_dict(torch.load(p/'best.pt'));return m.eval()


@torch.no_grad()
def diagnostic(m,p,lam):
    groups=[];rhs=[]
    for ix in torch.arange(len(p.ids),device=w.DEVICE).split(8):
        f=m(*p.items(ix));groups.append(f.gram().double());rhs.append(f.rhs(p.e[ix]).double())
    g=torch.cat(groups);h=torch.cat(rhs)
    z=identify(g,h,lam);use=torch.zeros_like(z)
    for i,j in p.pairs:use[j]=z[i]
    # Rank-revealing eigensolve only in the small frozen response space, for oracle diagnostics.
    eig,basis=torch.linalg.eigh((g+g.transpose(1,2))*.5)
    proj=(basis.transpose(1,2)@h[:,:,None]).squeeze(-1)
    oz=(basis@(torch.where(eig>eig[:,-1:]*1e-6,proj/eig.clamp_min(1e-12),0.)[:,:,None])).squeeze(-1)
    e0=p.e.double().square().mean((1,2));rows=[]
    for zz in (use,oz,z):
        err=e0-2*(zz*h).sum(1)+(zz*(g@zz[:,:,None]).squeeze(-1)).sum(1)
        rows.append((err*SCALE**2).cpu().numpy())
    return rows,(e0*SCALE**2).cpu().numpy()


def fit(arm,rank,seed,tr,va):
    d=loc(arm,rank,seed);d.mkdir(exist_ok=True,parents=True)
    if (d/'fit.json').exists():return w.read_json(d/'fit.json')
    torch.manual_seed(seed);m=net(arm,rank);rng=np.random.default_rng(seed)
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=1e-4)
    pairs=torch.tensor(tr.pairs,device=w.DEVICE);curve=[];best=float('inf');back=0;initial_grad=0.
    for epoch in range(37):
        sec=0;total=0;order=rng.permutation(len(pairs)) if epoch else np.array([],dtype=int)
        if epoch:
            w.sync();tic=time.perf_counter()
            for chunk in torch.tensor(order,device=w.DEVICE).split(8):
                i,j=pairs[chunk].T
                fs,z=solve_model(m,tr.items(i),tr.e[i],LAM)
                fq=m(*tr.items(j))
                if arm=='ordinary':
                    zq=identify(fq.gram(),fq.rhs(tr.e[j]),LAM).float()
                    loss=((fs.apply(z)-tr.e[i]).square().mean()+(fq.apply(zq)-tr.e[j]).square().mean())/2
                else:loss=(fq.apply(z)-tr.e[j]).square().mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
                if not back:initial_grad=float(norm);assert initial_grad>0 and torch.isfinite(norm)
                opt.step();total+=float(loss.detach())*len(i);back+=1
            w.sync();sec=time.perf_counter()-tic
        diagnostic_rows,base=diagnostic(m,va,LAM)
        score=float(va.balanced(diagnostic_rows[0]));assert np.isfinite(score)
        curve.append(dict(epoch=epoch,validation=score,oracle=float(va.balanced(diagnostic_rows[1])),
                          support_fit=float(va.balanced(diagnostic_rows[2])),train=total/max(len(order),1)*SCALE**2,
                          seconds=sec,order=hashlib.sha256(order.tobytes()).hexdigest()))
        if score<best:best=score;pick=epoch;torch.save(m.state_dict(),d/'best.pt')
        if epoch==20:opt.param_groups[0]['lr']*=.4
    rec=dict(arm=arm,rank=rank,seed=seed,selected=pick,validation=best,base=float(va.balanced(base)),
             params=sum(p.numel() for p in m.parameters()),pairs=len(pairs),backwards=back,epochs=36,
             first_grad=initial_grad,curve=curve,sha=w.digest(d/'best.pt'))
    w.save_json(d/'fit.json',rec);print(arm,rank,seed,pick,100*(1-best/rec['base']),flush=True)
    return rec


def main():
    panels={};data={r:fc.stream(r) for r in ('fit','selection')}
    def get(s):
        if s not in panels:panels[s]=[Panel(r,s,data[r]) for r in data]
        return panels[s]
    ranks=[4,16,64];screen={r:fit('cross',r,42,*get(42))['validation'] for r in ranks}
    rank=min(ranks,key=screen.get);records={}
    for s in SEEDS:
        for a,r in [('cross',rank),('ordinary',rank),('cosa',16)]:records[a,s]=fit(a,r,s,*get(s))
    scores={};chosen={};diag=[]
    for a,r in [('cross',rank),('ordinary',rank),('cosa',16),('linear',16)]:
        scores[a]=[]
        for lam in GRID:
            sc=[]
            for s in SEEDS:
                m=restore(a,r,s) if a!='linear' else OutputLinear(False).to(w.DEVICE)
                p=get(s)[1];values,base=diagnostic(m,p,lam);sc.append(p.balanced(values[0]))
            scores[a].append(sc)
        chosen[a]=GRID[np.argmin(np.mean(scores[a],axis=1))]
        for s in SEEDS:
            m=restore(a,r,s) if a!='linear' else OutputLinear(False).to(w.DEVICE)
            for role,p in zip(data,get(s)):
                values,base=diagnostic(m,p,chosen[a])
                for i,row in enumerate(p.ids):
                    diag.append(dict(arm=a,role=role,seed=s,file=row[0],start=row[2],base=base[i],
                        legal=values[0][i],oracle=values[1][i],support_fit=values[2][i]))
    pd.DataFrame(diag).to_csv(OUT/'oracle-fit-selection.csv.gz',index=False)
    w.save_json(OUT/'learned.json',dict(rank=rank,screen=screen,ridge=chosen,grid=GRID,scores=scores,
        selected_literature=min(['cosa','linear'],key=lambda a:min(np.mean(scores[a],axis=1))),
        weights={f'{a}/{s}':r['sha'] for (a,s),r in records.items()}))
    print('selected',rank,chosen,flush=True)


if __name__=='__main__':w.setup();main()
