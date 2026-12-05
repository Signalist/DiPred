"""Issue each candidate before loading its current label; score archived comparators on identical fields."""
import sys,time
from .design import *
from .estimate import config,Memory,solve
from .probe import pinv

NEW=('mean','gain','separate','transported','recursive','prior')
SCORES=('mse','reference','mean_mse','var_mse','step_mse','pred_energy','truth_energy','motion_dot','internal_mse','boundary_mse')


def measure(z,y,ref,last):
    e=z-y;ex=ref-y
    step=e.diff(dim=1,prepend=torch.zeros_like(e[:,:1]))
    lead=torch.stack((e.square().mean(-1),ex.square().mean(-1),step.square().mean(-1)),-1)
    rows=[]
    for lo,hi in BANDS.values():
        q=z[:,lo:hi];v=y[:,lo:hi];m=q.mean(1,keepdim=True);t=v.mean(1,keepdim=True)
        dot=lambda x:x.mean((1,2))
        rows.append(torch.stack([lead[:,lo:hi,0].mean(1),lead[:,lo:hi,1].mean(1),dot((m-t).square()),dot((q-m-v+t).square()),
                  lead[:,lo:hi,2].mean(1),dot((q-m).square()),dot((v-t).square()),dot((q-m)*(v-t)),
                  lead[:,max(lo,1):hi,2].mean(1),((z[:,0]-last)-(y[:,0]-last)).square().mean(1)],-1))
    return torch.stack(rows).cpu().numpy(),lead.cpu().numpy()


def string(v):return ' '.join(format(x,'.17g') for x in np.ravel(v))


@torch.no_grad()
def run(role):
    lock=w.read_json(OUT/'freeze.json');assert lock['register']==w.digest(OUT/'register.json')
    for seed in SEEDS:
        nets=models(seed);names=files(role,seed);assert names
        dst=OUT/'scores'/role/str(seed);dst.mkdir(parents=True,exist_ok=True)
        storage=CACHE/'issued'/role/str(seed);storage.mkdir(parents=True,exist_ok=True)
        configs={a:config(a,lock,seed) for a in NEW}
        for name in names:
            meta,oldraw=fields(role,name,seed);states={a:np.zeros((2,8)) for a in NEW};mem={a:Memory() for a in NEW}
            records=[];summ=[];leads=[];final=storage/(name+'.f32');tmp=final.with_suffix('.partial')
            if all(p.exists() for p in (dst/(name+'.npz'),dst/(name+'.csv.gz'),final)):continue
            with tmp.open('wb') as disk:
                for k,group in meta.groupby('k'):
                    m=group.set_index('arm');p=snap(role,name,k);sha=w.digest(p);args=issue_args(p)
                    def fetch(a):
                        row=m.loc[a];v=oldraw[int(row.offset)]
                        assert row.snapshot==sha and row.issued==fieldhash(v)
                        return gpu(v)[None]
                    r=fetch('map')
                    w.sync();t0=time.perf_counter();d=Design(args,r,nets,False);w.sync();build=1000*(time.perf_counter()-t0)
                    forecasts={a:fetch(a) for a in BASE};offsets={};row_by_arm={}
                    for a in BASE+NEW:
                        if a in NEW:
                            w.sync();t0=time.perf_counter()
                            pred=block(d.ref+SCALE*d.delta(gpu(states[a])));w.sync();ms=1000*(time.perf_counter()-t0)
                            v=pred[0].cpu().contiguous();hsh=w.array_hash(v)
                            if hsh not in offsets:
                                offsets[hsh]=disk.tell()//(v.numel()*4);disk.write(v.numpy().tobytes())
                            offset=offsets[hsh];forecasts[a]=pred
                        else:hsh=m.loc[a].issued;offset=int(m.loc[a].offset);ms=np.nan
                        row=dict(file=name,cohort=m.loc['map'].cohort,role=role,seed=seed,k=k,arm=a,issue=m.loc['map'].issue,
                            snapshot=sha,labels_before=200*k,issued=hsh,offset=offset,source='new' if a in NEW else 'base',
                            z_before=string(states[a]) if a in NEW else '',build_ms=build if a in NEW else np.nan,apply_ms=ms)
                        records.append(row);row_by_arm[a]=row
                    disk.flush()
                    # This is the first lookup of the current label in this issue.
                    truth=gpu(np.load(p.with_name(str(k)+'-label.npy')));y=flat(truth).double()
                    for a,pred in forecasts.items():
                        q,l=measure(flat(pred).double(),y,d.ref,args[0][0,:,-1].double().flatten(1));summ.append(q);leads.append(l)
                    w.sync();tic=time.perf_counter();fact=d.facts(truth);w.sync();stats_ms=1000*(time.perf_counter()-tic)
                    g,h=fact['G'],fact['h'];e=fact['e2'];sing=np.linalg.eigvalsh(g)
                    for a in NEW:
                        t0=time.perf_counter();diag,ret,kind=configs[a];gg,hh=mem[a].update(g,h,ret)
                        z=solve(gg,hh,diag,kind);ms=(time.perf_counter()-t0)*1000
                        if kind=='transported':pen=.1*PULL/8
                        else:pen=np.eye(8)*diag[:,None,:]/8
                        row=row_by_arm[a];row.update(z_after=string(z),change=float(np.linalg.norm(z-states[a])),stats_ms=stats_ms,solve_ms=ms,
                             condition=string(np.linalg.cond(gg+pen)),min_eigen=string(sing[:,0]),max_eigen=string(sing[:,-1]),
                             gram_rank=string((sing>sing[:,-1:]*1e-12).sum(1)),
                             support_after=float((e-2*(z*h).sum(-1)+(z*(g@z[...,None])[...,0]).sum(-1)).mean()*SCALE**2))
                        states[a]=z
            publish_field(tmp,final);pd.DataFrame(records).to_csv(dst/(name+'.csv.gz'),index=False)
            np.savez_compressed(dst/(name+'.npz'),parts=np.stack(summ),lead=np.stack(leads),part_names=SCORES,
                                band_names=list(BANDS),lead_names=['mse','map_mse','step_mse'])
        print('physical issues',role,seed,len(names),flush=True)


if __name__=='__main__':
    w.setup()
    for role in sys.argv[1:]:run(role)
