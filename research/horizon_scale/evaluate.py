"""Score physical fields, archive exact issued arrays and isolate feedback inheritance."""
import sys,time,hashlib,io,tarfile
import numpy as np
import pandas as pd
import torch
from .data import CFG,CACHE,OUT,HERE,DEVICE,get,setup,sync,save_json,read_json,digest,array_hash
from .model import Head
from .train import delta,constants
from research.structured_residual.core import Native,Corrector,correction


def moments(r,d):
    r,d=r.double(),d.double()
    v=torch.stack([r.square().mean((-1,-2)),(r-d).square().mean((-1,-2)),2*(r*d).mean((-1,-2)),d.square().mean((-1,-2))],-1)
    # batch, block, channel, frame, metric -> batch, channel, global lead, metric
    assert torch.allclose(v[...,0]-v[...,1],v[...,2]-v[...,3],rtol=1e-8,atol=1e-13)
    return v.transpose(1,2).flatten(2,3).cpu().numpy()


def basepath(l,kind):
    if kind=='old':return OUT/'A'/str(l)/'old'
    return OUT/read_json(OUT/'selection.json')['lengths'][str(l)]['directory']


def restore(path,snapshot='best'):
    rec=read_json(path/'fit.json');p=path/(snapshot+'.pt')
    assert digest(p)==rec[snapshot]
    net=Head(rec['arm'],rec['width'],rec['L'],rec['mode']!='A').to(DEVICE)
    net.load_state_dict(torch.load(p,map_location=DEVICE))
    return net.eval()


class Record:
    def __init__(self,suite,role,l,arm,seed,ids,store=True):
        self.folder=OUT/suite/role/str(l)/arm
        self.folder.mkdir(exist_ok=True,parents=True)
        self.ids=ids;self.rows=[];self.arr=[];self.seed=seed;self.store=store
        if store:
            loc=CACHE/'issued'/suite/role/str(l)/arm
            loc.mkdir(parents=True,exist_ok=True)
            self.stream=(loc/(str(seed)+'.f32')).open('wb')
    def issue(self,indices,b,z,**meta):
        host=z.detach().cpu().contiguous()
        if self.store:
            self.stream.write(host.numpy().tobytes());self.stream.flush()
        for i,base,v in zip(indices,b.detach().cpu(),host):
            name,group,start,common=self.ids[i]
            self.rows.append(dict(file=name,group=group,start=start,common=bool(common),b=array_hash(base),issued=array_hash(v),**meta))
    def score(self,y,ref,z):
        self.arr.append(moments(y.double()-ref.double(),z.double()-ref.double()))
    def finish(self,seconds=0):
        if self.store:self.stream.close()
        assert len(self.rows)==len(self.ids)
        np.savez_compressed(self.folder/(str(self.seed)+'.npz'),v=np.concatenate(self.arr))
        pd.DataFrame(self.rows).to_csv(self.folder/(str(self.seed)+'.csv.gz'),index=False)
        return dict(seconds=seconds,windows=len(self.ids))


@torch.no_grad()
def open_study(role):
    times=[]
    for l in CFG['lengths']:
        (h,b,y),ids,_=get(role,l)
        options=[('Native',0,None)]
        for seed in CFG['seeds']:
            for kind in ('old','direct'):
                for snap in ('best','short'):
                    options.append((kind+('-short' if snap=='short' else ''),seed,restore(basepath(l,kind)/str(seed),snap)))
        for arm,seed,net in options:
            rec=Record('open',role,l,arm,seed,ids)
            sync();tic=time.perf_counter()
            for j in range(0,len(ids),8):
                stop=min(len(ids),j+8);sl=slice(j,stop)
                z=b[sl] if net is None else b[sl]+delta(net,h[sl],b[sl])
                rec.issue(range(j,stop),b[sl],z);rec.score(y[sl],b[sl],z)
            times.append(dict(L=l,arm=arm,seed=seed,**rec.finish(time.perf_counter()-tic)))
        print('A',role,l,len(ids),flush=True)
    pd.DataFrame(times).to_csv(OUT/('open-'+role+'-cost.csv'),index=False)


@torch.no_grad()
def closed(role):
    assert (OUT/'open-assessment-cost.csv').exists()
    native=Native(device=DEVICE);times=[]
    for l in CFG['lengths']:
        (h,b,y),ids,_=get(role,l)
        for kind in ('old','direct'):
            for seed in CFG['seeds']:
                net=restore(basepath(l,kind)/str(seed))
                records={tag:Record('closed',role,l,kind+'-'+tag,seed,ids,store=tag!='instant') for tag in ('issued','inherited','instant')}
                sync();tic=time.perf_counter();calls=native.calls
                for j in range(0,len(ids),8):
                    sl=slice(j,j+8);initial=h[sl];path=[];issued=[]
                    for ix in range(l//20):
                        raw=b[sl,0] if ix==0 else native(issued[-1].contiguous())
                        path.append(raw)
                        # Causal model uses all available raw blocks from this issue.
                        if kind=="old":
                            pred=delta(net,issued[-1] if ix else initial,raw[:,None])[:,0]
                        else:
                            pred=delta(net,initial,torch.stack(path,1))[:,-1]
                        issued.append(raw+pred)
                    z=torch.stack(issued,1);raw=torch.stack(path,1)
                    for tag,ref,v in [('issued',b[sl],z),('inherited',b[sl],raw),('instant',raw,z)]:
                        rec=records[tag];rec.issue(range(j,j+len(z)),ref,v);rec.score(y[sl],ref,v)
                for r in records.values():r.finish()
                times.append(dict(L=l,arm=kind,seed=seed,seconds=time.perf_counter()-tic,extra_backbone_batches=native.calls-calls))
        print('B',role,l,len(ids),flush=True)
    pd.DataFrame(times).to_csv(OUT/('closed-'+role+'-cost.csv'),index=False)


@torch.no_grad()
def historical():
    folder=HERE.parent/'structured_residual/results/release'
    native=Native(device=DEVICE)
    (h,b,y),cases,_=get('assessment',600)
    idx=[i for i,row in enumerate(cases) if row[2] in (40,220)]
    h,b,y=h[idx],b[idx],y[idx]
    names=[cases[i] for i in idx]
    # Preserve the old HDF5 cohort order, including batch 16, for bit-level replay.
    data=pd.read_csv(folder/'per_trajectory.csv')
    results=[]
    for seed in CFG['seeds']:
        with tarfile.open(folder/f'formal-{seed}.tar.gz') as tar:
            prefix=f'formal/{seed}/C0-0/'
            ck=torch.load(io.BytesIO(tar.extractfile(prefix+'model.pt').read()),map_location=DEVICE)
            registry=pd.read_csv(tar.extractfile(prefix+'cohort.csv'))
        lookup={(r[0],r[2]):i for i,r in enumerate(names)}
        order=[lookup[(r.file,r.start)] for r in registry.itertuples()]
        net=Corrector('C').to(DEVICE);net.load_state_dict(ck['model']);net.eval()
        for pos in range(0,len(order),16):
            ii=order[pos:pos+16];hh=h[ii]
            paths={k:[] for k in ('native','closed','raw','open')}
            for j in range(30):
                raw=native(paths['closed'][-1] if j else hh)
                hist=paths['closed'][-1] if j else hh
                raw0=native(paths['native'][-1] if j else hh)
                prev=paths['native'][-1] if j else hh
                paths['closed'].append(raw+correction(net,hh,hist,raw,ck['mean'],ck['scale']))
                paths['open'].append(raw0+correction(net,hh,prev,raw0,ck['mean'],ck['scale']))
                paths['raw'].append(raw);paths['native'].append(raw0)
            for arm,seq in paths.items():
                err=(torch.stack(seq,1).double()-y[ii].double()).square().mean((2,4,5)).flatten(1).cpu().numpy()
                for i,v in zip(ii,err):
                    for l in CFG['lengths']:
                        results.append(dict(file=names[i][0],start=names[i][2],seed=seed,L=l,arm=arm,mse=v[:l].mean(),last=v[l-1]))
    out=pd.DataFrame(results);out.to_csv(OUT/'historical-replay.csv',index=False)
    orig=data[(data.arm=='C0')&(data.segment=='1-600')].copy();orig['seed']=orig.seed.astype(int)
    replay=out[(out.arm=='closed')&(out.L==600)].groupby(['seed','file']).mse.mean().rename('replay')
    comp=orig.set_index(['seed','file']).join(replay)
    comp[['mse','replay']].to_csv(OUT/'historical-match.csv')
    print('C0 relative replay difference',((comp.mse-comp.replay).abs()/comp.mse).max())


if __name__=='__main__':
    setup()
    action=sys.argv[1]
    if action=='historical':historical()
    elif action=='open':open_study(sys.argv[2])
    else:closed(sys.argv[2])
