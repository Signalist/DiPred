"""Issue all matched forecasts before reveal; archive float32 fields and physical errors."""
import sys,time
import numpy as np
import pandas as pd
import torch
from research.window_transfer.train import restored
from research.window_transfer.score import statistics,METRICS
from .common import ARMS,CACHE,HERE,OUT,parent,delta,restore,variability
from .panels import stream

BASE=('Native','C0','always','hold','motion')
EXTRA={'map_zero':('map','zero'),'GF_mean':('GF','spatialmean'),
       'GF_reverse':('GF','reverse'),'GF_reverse_pair':('GF','reverse_pair')}
LEGACY=('prior_map','prior_GF')
COMMON=[1,2,6,7]
VARYING=[0,3,4,5]


class Bank:
    def __init__(self):
        self.records=[];self.pending=None;self.latest=None

    def begin(self,h,b,t):
        if self.pending is not None:raise ValueError('unrevealed issue')
        if self.latest is not None:
            assert torch.equal(h,self.latest) and abs(t-self.records[-1][2]-4)<2e-5
        self.pending=(h,b,t)

    def args(self,lag):
        if self.pending is None or not 0<=lag<=len(self.records):raise ValueError('unavailable source')
        h,b,t=self.pending
        if lag:
            mb,mr,source,_,_=self.records[-lag]
            assert abs(t-source-4*lag)<2e-5
        else:
            mb=mr=torch.zeros_like(b);source=t
        return (h,b,mb,mr,torch.tensor([lag>0],device=b.device),b.new_tensor([[source,t]]))

    def reveal(self,y):
        if self.pending is None or self.pending[1].shape!=y.shape:raise ValueError('expected complete pending issue')
        _,b,t=self.pending;r=y.detach()-b
        self.records.append((b,r,t,float(variability(r)),parent.gpu_hash(r[0])))
        self.latest=y[:,-1].detach().clone();self.pending=None


@torch.no_grad()
def issue(bank,models,c0):
    h,b,t=bank.pending;n=len(bank.records)
    base=b+parent.old_delta(c0,h,b)
    common=bank.args(min(1,n))
    for arm in BASE:
        tic=time.perf_counter()
        if arm=='Native':z=b
        elif arm=='C0':z=base
        elif arm=='always':z=base+delta(models[arm],arm,*common)
        else:
            last=h[:,:,-1:];slope=(last-h[:,:,:1])/19 if arm=='motion' else torch.zeros_like(last)
            lead=torch.arange(1,201,device=b.device)[None,None,:,None,None]
            z=parent.blocked(last+slope*lead)
        parent.sync()
        yield arm,0,z,base,1000*(time.perf_counter()-tic)
    for age in range(1,n+1) if n else (0,):
        args=bank.args(age)
        arms=list(ARMS)+list(EXTRA)+(list(LEGACY) if age<=1 else [])
        for tag in arms:
            arm,intervention=EXTRA.get(tag,(tag,None))
            tic=time.perf_counter()
            if intervention=='reverse_pair':
                h,b,mb,mr,v,clock=args
                increment=delta(models[arm],arm,h,b,mb.flip((1,3)),mr.flip((1,3)),v,clock)
            else:
                increment=delta(models[arm],arm,*args,intervention=intervention)
            z=base+increment
            parent.sync()
            yield tag,age,z,base,1000*(time.perf_counter()-tic)


@torch.no_grad()
def run(role,seed,src):
    (h,b,y),ids,_,clock=src
    models={a:restore(a,seed) for a in ARMS}
    for a in ('always','map','GF'):
        models[a if a=='always' else 'prior_'+a]=restored(a,seed)
    c0=parent.old_model('direct0',seed)
    root=OUT/'scores'/role/str(seed);root.mkdir(parents=True,exist_ok=True)
    cache=CACHE/'issued'/role/str(seed);cache.mkdir(parents=True,exist_ok=True)
    for name in dict.fromkeys(r[0] for r in ids):
        which=[i for i,r in enumerate(ids) if r[0]==name]
        bank=Bank();rows=[];values=[];reference=[]
        final=cache/(name+'.f32');tmp=final.with_suffix('.partial')
        with tmp.open('wb') as handle:
            for k,i in enumerate(which):
                _,group,start,_=ids[i];assert start==k*200
                hh=h[i:i+1];bb=b[i:i+1];t=float(clock[i]);bank.begin(hh,bb,t)
                h_sha=parent.gpu_hash(hh[0]);b_sha=parent.gpu_hash(bb[0])
                pending=[];offsets={}
                for arm,lag,z,base,ms in issue(bank,models,c0):
                    field=z[0].cpu().contiguous();sha=parent.array_hash(field);arr=field.numpy()
                    if sha not in offsets:
                        offsets[sha]=handle.tell()//arr.nbytes
                        handle.write(arr.tobytes())
                    source=bank.records[-lag] if lag else None
                    rows.append(dict(file=name,group=group,seed=seed,arm=arm,lag=lag,start=start,issue=t,
                                     H=h_sha,B=b_sha,issued=sha,offset=offsets[sha],source_start=start-200*lag if lag else -1,
                                     source_issue=source[2] if lag else None,source_R=source[4] if lag else '-',
                                     source_B=parent.gpu_hash(source[0][0]) if lag else '-',spread=source[3] if lag else None,
                                     infer_increment_ms=ms))
                    pending.append(z)
                handle.flush()
                # The current label is first read only after all fields have been sent to the sink.
                truth=y[i:i+1]
                for j,z in enumerate(pending):
                    stats=statistics(z,bb,base,truth,hh)
                    if j==0:reference.append(stats[...,COMMON])
                    values.append(stats[...,VARYING])
                bank.reveal(truth)
        tmp.replace(final)
        np.savez_compressed(root/(name+'.npz'),shared=np.stack(reference),values=np.stack(values),
                            shared_names=np.array(METRICS)[COMMON],value_names=np.array(METRICS)[VARYING])
        pd.DataFrame(rows).to_csv(root/(name+'.csv.gz'),index=False)
    print(role,seed,'complete',len(ids),flush=True)


def main(roles):
    from .lock import check
    check()
    lock=parent.read_json(OUT/'freeze.json')
    assert lock['registration']==parent.digest(OUT/'registration.json')
    for folder,weights in [(OUT,lock['weights']),(parent.OUT,lock['references'])]:
        for rel,sha in weights.items():assert parent.digest(folder/rel)==sha
    for seed,sha in lock['c0'].items():
        assert parent.digest(parent.data.OUT/'C'/'200'/'direct0'/seed/'best.pt')==sha
    for role in roles:
        src=stream(role)
        for seed in parent.SEEDS:run(role,seed,src)


if __name__=='__main__':parent.setup();main(sys.argv[1:])
