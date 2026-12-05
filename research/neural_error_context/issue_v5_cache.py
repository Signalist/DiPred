"""Read the prespecified windows, issue unchanged native once and freeze physical tensor identities."""
import argparse
import json
from pathlib import Path
import torch
from dataset_v5 import ROOT,LOCAL
from external_data import read_window
from fit_state import device,restored,WEIGHTS
from state_data import Native,LinearStageRelease,load_one,predict_cached,acquire,unpack,UNIT,CHECKPOINT,file_hash,digest

@torch.inference_mode()
def build(role):
    device();manifest=ROOT/'reservation.json'
    if role in ('confirmation','replication'):
        lock=json.loads((ROOT/f'freeze_{role}.json').read_text())
        assert file_hash(manifest)==lock['reservation_sha256']
        for name,h in lock['files'].items():assert file_hash(ROOT/name)==h,name
    records=json.loads(manifest.read_text())['panels'][role]
    supplement=None
    if role=='sim_validation':
        file=ROOT/'sim_validation_supplement.json'
        extra=json.loads(file.read_text())['records'];records=records+extra;supplement=file_hash(file)
    out=LOCAL/role;out.mkdir(parents=True,exist_ok=True)
    native=Native();direct=restored('direct_long',42);ln=LinearStageRelease();simple=load_one('simple',42)
    stats=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
    made=[]
    for r in records:
        for rate in r['rates']:
            case=r.copy();case['stride']*=rate;case['dt']*=rate
            length=(r['dims'][0]+case['stride']-1)//case['stride']
            count=4 if role in ('sim_fit','sim_validation') else 3
            origins=sorted(set([round(t*(length-40)/(count-1)) for t in range(count)]))
            boundaries=None
            if role in ('confirmation','replication') and r['rates']==[1,2]:
                nominal=(r['dims'][0]+r['stride']-1)//r['stride']
                earliest=38
                latest=((nominal-41)//2)*2
                boundaries=sorted({earliest+2*round(t*((latest-earliest)//2)/(count-1)) for t in range(count)})
                origins=[idx//rate-19 for idx in boundaries]
                assert all(0<=o and o+40<=length for o in origins)

            name=f"{r['domain']}-{r['file']}-r{rate}.pt"
            dst=out/name;record=out/(name+'.json')
            if record.exists() and dst.exists():
                prev=json.loads(record.read_text())
                if prev['reservation']==file_hash(manifest) and prev['sha256']==file_hash(dst):made.append(prev);continue
            uv,t=read_window(case,origins);x=uv[:,:,:20].cuda().contiguous();y=uv[:,:,20:].contiguous()
            b,f,l,calls=acquire(native,x,ln);assert calls==4*len(x)
            v=b+UNIT*unpack(direct((f-stats['mean'])/stats['scale'])[0])
            raw=dict(x=x.cpu(),y=y,b=b.cpu(),v=v.cpu(),linear=l.cpu(),simple=predict_cached(simple,native,x,b).cpu())
            assert all(tensor.isfinite().all() for tensor in raw.values())
            temp=dst.with_suffix('.part');torch.save(raw,temp);temp.replace(dst)
            rec=dict(domain=r['domain'],group=r['group'],file=r['file'],cache=name,origins=origins,t=t,raw_boundary=[(o+19)*case['stride'] for o in origins],rate=rate,dt=case['dt'],native_calls=len(x),denoise=calls,sha256=file_hash(dst),x_sha256=digest(raw['x']),y_sha256=digest(raw['y']),reservation=file_hash(manifest))
            record.write_text(json.dumps(rec,sort_keys=True));made.append(rec)
        print(role,len(made),r['file'],flush=True)
    (ROOT/f'{role}_cache.json').write_text(json.dumps(dict(records=made,additional_validation=supplement,DiPred=file_hash(CHECKPOINT),sampler=[99,66,33,0],source_weights=file_hash(WEIGHTS/'direct_long_42_best.pt') if (WEIGHTS/'direct_long_42_best.pt').exists() else str(WEIGHTS)),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('role',choices=['sim_fit','sim_validation','confirmation','replication']);build(p.parse_args().role)
