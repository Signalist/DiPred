"""Warm end-to-end latency distributions include query transfer, retrieval and host-visible forecast."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from complement.data import cases,read,WEIGHTS,OUT as OLD
from complement.followup import ConditionalHandoff
from .engines import ROOT,Suite,SCHEDULES
from .evaluate import ARMS,configure

def settings():
    yield from ((a,None) for a in ARMS)
    for arm in ('handoff','small_handoff'):
        for plan in SCHEDULES:
            if plan!=(4,16):yield arm,plan
    yield 'state',None

class Entry:
    def __init__(self,arm,plan):
        self.arm=arm;self.plan=plan;self.suite=Suite(seed=42)
        if arm=='state':self.state=ConditionalHandoff(42)
    def __call__(self,x,H):
        if self.arm=='state':
            v,c,_=self.state(x,H);return v,c
        v,c=self.suite.run(self.arm,x,H,schedule=self.plan)
        return v,x.new_full((len(x),),c)
    def bytes(self):
        paths=self.suite.assets if self.arm!='state' else {WEIGHTS/'analog_forced.pt',WEIGHTS/'fno_forced_42.pt',OLD/'stopping_forced_42.json'}
        return sum(p.stat().st_size for p in paths)

def label(arm,plan):
    return arm if plan is None else arm+'_'+'_'.join(map(str,plan))

@torch.inference_mode()
def accuracy():
    configure('cuda');rows=[]
    for tag in ('forced_dev','forced_test'):
        src=cases(tag)
        for arm,plan in settings():
            e=Entry(arm,plan)
            for i in range(0,len(src),6):
                rs=src[i:i+6];x=read(rs,0,20);y=read(rs,20,1200)
                v,c=e(x,1200);err=(v-y).square().mean((1,3,4)).cpu()
                for r,count,loss in zip(rs,c.tolist(),err):
                    rows.append(dict(tag=tag,file=r['file'],condition=r['re'],start=r['start'],arm=label(arm,plan),
                        calls=count,mse20=float(loss[:20].mean()),mse200=float(loss[:200].mean()),tail200=float(loss[160:200].mean()),
                        mse400=float(loss[:400].mean()),mse800=float(loss[:800].mean()),mse1200=float(loss.mean())))
    pd.DataFrame(rows).to_csv(ROOT/'results/curve_accuracy.csv.gz',index=False)

@torch.inference_mode()
def timing():
    configure('cuda')
    src=cases('forced_dev')
    # One prefix per physical file, alternating Reynolds groups in the benchmark sample.
    groups={}
    for r in src:
        if r['start']==0:groups.setdefault(r['re'],[]).append(r)
    sample=[rs[i] for i in range(min(4,min(map(len,groups.values())))) for rs in groups.values()]
    inputs=[read([r],0,20).cpu().contiguous() for r in sample]
    rows=[];rng=np.random.default_rng(771);entries=list(settings());rng.shuffle(entries)
    for arm,plan in entries:
        for H in (200,1200):
            torch.cuda.synchronize();t=time.perf_counter();e=Entry(arm,plan)
            v,c=e(inputs[0].to('cuda'),H);v.contiguous().cpu();torch.cuda.synchronize()
            cold=time.perf_counter()-t
            for _ in range(2):e(inputs[0].to('cuda'),H)[0].contiguous().cpu()
            for rep in range(3):
                for j in rng.permutation(len(inputs)):
                    torch.cuda.synchronize();t=time.perf_counter()
                    z,c=e(inputs[j].to('cuda'),H)
                    material=z.contiguous().cpu()
                    torch.cuda.synchronize();lat=time.perf_counter()-t
                    assert material.shape[2]==H and torch.isfinite(material[:, :, -1]).all()
                    rows.append(dict(arm=label(arm,plan),horizon=H,file=sample[j]['file'],repetition=rep,seconds=lat,
                                     calls=int(c.item()),weights_bytes=e.bytes(),output_bytes=material.numel()*material.element_size(),cold_seconds=cold))
    df=pd.DataFrame(rows);df.to_csv(ROOT/'results/latency_samples.csv.gz',index=False)
    meta=dict(gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,scope='pageable host float32 input to materialized contiguous host float32 output',seed=42,
              independent_prefixes=len(inputs),repetitions=3,warmup=2,notes='single-trajectory inference; reference library resident after separate cold measurement')
    (ROOT/'results/timing.json').write_text(json.dumps(meta,indent=2)+'\n')

if __name__=='__main__':
    import sys
    accuracy() if sys.argv[1]=='accuracy' else timing()
