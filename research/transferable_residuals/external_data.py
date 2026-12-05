"""Issue a locked panel. Decode targets only after candidate and panel identities are fixed."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch
from torch.nn import functional as F
from fit_state import WEIGHTS,device,restored
from state_data import Native,LinearStageRelease,load_one,predict_cached,acquire,unpack,UNIT,CHECKPOINT,file_hash
from transfer import KIT,ALT
from reserve import ARCH,ROOT

CACHE=Path(os.environ.get('DIPRED_NEW_PANEL_CACHE','/tmp/dipred-transferable-residuals'))


def read_window(r,origins):
    path=ARCH/r.get('geometry',r['domain'])/'hf_dataset'/r.get('modality','real')/r['shard']
    with pa.memory_map(str(path)) as f:
        reader=pa.ipc.open_stream(f,options=pa.ipc.IpcReadOptions(included_fields=[0,1,2,13]))
        for _ in range(r['batch']+1):batch=reader.read_next_batch()
        row=r['row'];assert batch['sim_id'][row].as_py()==r['file']
        t=np.frombuffer(batch['t'][row].as_buffer(),'<f8')[::r['stride']]
        assert np.allclose(np.diff(t),r['dt'],atol=2e-5)
        fields=[np.frombuffer(batch[c][row].as_buffer(),'<f4').reshape(r['dims'])[::r['stride']] for c in ('u','v')]
        uv=[]
        for start in origins:
            arr=np.stack([field[start:start+40] for field in fields],1)
            uv.append(F.interpolate(torch.from_numpy(arr),size=(32,64),mode='area').transpose(0,1))
        return torch.stack(uv).contiguous(),t[np.array(origins)].tolist()


@torch.inference_mode()
def build(phase):
    device();cache=CACHE/phase;cache.mkdir(parents=True,exist_ok=True)
    lock=json.loads((ROOT/f'freeze_{phase}.json').read_text())
    registry=ROOT/(phase+'_reservation.json' if phase in ('foil','settings','paired') else 'reservation.json')
    assert file_hash(registry)==lock['reservation_sha256']
    for path,h in lock['weights'].items():assert file_hash(ROOT/path)==h,path
    panel=json.loads(registry.read_text())
    native=Native();direct=restored('direct_long',42)
    norm=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
    linear=LinearStageRelease();simple=load_one('simple',42)
    sys.path.insert(0,str(KIT));from load_baseline import load_baseline
    fno,_=load_baseline(str(ALT),device='cuda');fno.eval()
    mi,mt,si,st=[a.cuda() for a in torch.load(KIT/'example_data/mean_std_real.pt')]
    si=torch.where(si==0,torch.ones_like(si),si);st=torch.where(st==0,torch.ones_like(st),st)
    records=[]
    panel_rows=panel['records'] if 'records' in panel else panel['panels'][phase]
    for r in panel_rows:
        origins=r['origins'] if 'origins' in r else panel['origins']
        uv,t=read_window(r,origins);x=uv[:,:,:20].cuda().contiguous()
        b,f,lin,calls=acquire(native,x,linear);assert calls==4*len(x)
        simple_pred=predict_cached(simple,native,x,b)
        v=b+UNIT*unpack(direct((f-norm['mean'])/norm['scale'])[0])
        three=torch.cat((x,torch.zeros_like(x[:,:1])),1).permute(0,2,3,4,1)
        alt=(fno((three-mi)/si)*st+mt)[...,:2].permute(0,4,1,2,3)
        payload=dict(x=x.cpu(),y=uv[:,:,20:].contiguous(),b=b.cpu(),v=v.cpu(),fno=alt.cpu(),simple=simple_pred.cpu(),linear=lin.cpu())
        assert all(a.isfinite().all() for a in payload.values()),r['file']
        fname=r['domain']+'-'+r['file']+'.pt';torch.save(payload,cache/fname)
        records.append(dict(domain=r['domain'],file=r['file'],group=r['group'],origins=origins,t=t,dt=r['dt'],
            cache=fname,sha256=file_hash(cache/fname),x_sha256=hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest(),
            y_sha256=hashlib.sha256(payload['y'].numpy().tobytes()).hexdigest(),denoising_evaluations=calls))
    (ROOT/f'{phase}_cache.json').write_text(json.dumps(dict(records=records,DiPred=file_hash(CHECKPOINT),FNO=file_hash(ALT),
       FNO_norm=file_hash(KIT/'example_data/mean_std_real.pt'),freeze=file_hash(ROOT/f'freeze_{phase}.json')),indent=2)+'\n')
    print(phase,len(records),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['confirm','reserve','foil','settings','paired']);build(p.parse_args().phase)
