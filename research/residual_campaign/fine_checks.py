import argparse
import csv
import json
import time
import torch
from common import legal,load
from fine_infer import FineForecast
from fine_point import FinePoint,ROOT,fields
from fit_state import load_split,WEIGHTS,device
from state_data import file_hash,CHECKPOINT,OUT

def micro():
    tr,raw=load('fit'),load_split('fit')
    z,f,e=(q[[0,-1]].cuda() for q in (tr['z'],raw['f'],tr['e']))
    weights=torch.load(ROOT/'fine_fine_42.pt')['weights']
    torch.manual_seed(42)
    m=FinePoint('fine').cuda().to(memory_format=torch.channels_last)
    m.mean.copy_(weights['mean'])
    m.scale.copy_(weights['scale'])
    opt=torch.optim.AdamW(m.parameters(),lr=.002)
    hist=[]
    for j in range(151):
        d=m(z,f)
        error=(d-e).square().mean()
        opt.zero_grad(set_to_none=True)
        (error/.02**2).backward()
        grad=float(m.encoder[0].weight.grad.norm())
        if j==0:assert d.count_nonzero()==0
        if j==1:assert grad>0
        hist.append(dict(step=j,mse=float(error),encoder_grad=grad,peak=float(d.abs().max())))
        if j<150:opt.step()
    assert hist[-1]['mse']<hist[0]['mse']
    with (ROOT/'fine_micro.csv').open('w',newline='') as o:
        writer=csv.DictWriter(o,hist[0]);writer.writeheader();writer.writerows(hist)

@torch.inference_mode()
def replay(a):
    model=FineForecast('fine',42,a.tag)
    ref,raw=load('source_selection'),load_split('source_selection')
    x=raw['x'][:4].cuda()
    b,v,z,f=model.context(x)
    expected={k:t[:4].cuda() for k,t in [('b',raw['b']),('v',ref['base']),('z',ref['z']),('f',raw['f'])]}
    errors={}
    for k,t in dict(b=b,v=v,z=z,f=f).items():
        errors[k]=float((expected[k]-t).abs().max())
        torch.testing.assert_close(t,expected[k],atol=3e-5,rtol=3e-5)
    pred=v+model.point(z,f)
    archival=expected['v']+model.point(expected['z'],expected['f'])
    errors['output_physical_max']=float((pred-archival).abs().max())
    errors['output_physical_rms']=float((pred-archival).square().mean().sqrt())
    obs=raw['y'][:4].cuda()
    errors['output_lead_MSE_max_gap']=float(((pred-obs).square().mean((1,3,4))-(archival-obs).square().mean((1,3,4))).abs().max())
    print(errors,flush=True)
    assert errors['output_physical_rms']<2.e-6 and errors['output_lead_MSE_max_gap']<1.e-8
    bx,vx,zx,fx=model.context(x[:1])
    costs=[]
    for name,fn in [('native+direct',lambda:model.context(x[:1])),('B-only',lambda:model.point(zx,fx)),('complete',lambda:model(x[:1]))]:
        for _ in range(4):fn()
        for rep in range(20):
            torch.cuda.synchronize()
            start=time.perf_counter(); fn(); torch.cuda.synchronize()
            costs.append(dict(path=name,repeat=rep,ms=1000*(time.perf_counter()-start)))
    with (ROOT/f'fine_timing{a.tag}.csv').open('w',newline='') as o:
        writer=csv.DictWriter(o,costs[0]);writer.writeheader();writer.writerows(costs)
    info=json.loads((OUT/'cache.json').read_text())
    meta=dict(replay_errors=errors,calls_per_example=4,members=1,point_evaluations=1,point_parameters=sum(p.numel() for p in model.point.parameters()),
        base_parameters=sum(p.numel() for p in model.direct.parameters()),native_parameters=sum(p.numel() for p in model.native.net.parameters()),
        trainable_base_parameters=0,backbone_sha256=file_hash(CHECKPOINT),normalization_sha256=file_hash(WEIGHTS/'normalization.pt'),
        direct_sha256=file_hash(WEIGHTS/'direct_long_42_best.pt'),simple_sha256=file_hash(WEIGHTS/'simple_fit_42_best.pt'),
        point_sha256=file_hash(ROOT/f'fine_fine_42{a.tag}.pt'),sampler=info['sampler'],splits={r:{key:v[key] for key in ('cache','split','calls')} for r,v in info['splits'].items()})
    (ROOT/f'fine_replay{a.tag}.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='')
    p.add_argument('--micro',action='store_true')
    a=p.parse_args()
    device()
    if a.micro:micro()
    replay(a)
