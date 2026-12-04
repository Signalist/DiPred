import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from fit_state import WEIGHTS,load_split,device
from state_data import OUT,file_hash,CHECKPOINT
from wave_forecast import Forecast
from wave_model import ROOT,ARMS,Wave
from score_wave import first_cross,counts

def main():
    device()
    proof={}
    ids=['split','file','origin','arm','seed']
    manifest=json.loads((OUT/'cache.json').read_text())
    sets=[{r['file'] for r in val['rows']} for val in manifest['splits'].values()]
    assert sum(map(len,sets))==len(set.union(*sets))
    with torch.inference_mode():
        block=load_split('source_selection')
        for task,leads in [('prefix',12),('future',20)]:
            f=pd.read_csv(ROOT/f'{task}_frames.csv.gz')
            w=pd.read_csv(ROOT/f'{task}_windows.csv.gz').query("arm!='clock'")
            g=f.groupby(ids)
            assert (g.size()==leads).all() and (g.lead.nunique()==leads).all()
            idx=w.set_index(ids)
            np.testing.assert_allclose(g.mse.mean().reindex(idx.index),idx.mse,atol=7e-10)
            assert (w.timely<=w.both).all() and (w.both<=w.true_events).all() and (w.both<=w.alarms).all()
            length=8 if task=='prefix' else 20
            x=block['x'][:4,:,:length].cuda()
            y=(block['x'][:4,:,8:] if task=='prefix' else block['y'][:4]).cuda()
            runner=Forecast(task,'local',42)
            pred=runner(x)
            measured=(pred-y).square().mean((1,3,4)).cpu().numpy()
            saved=f.query("split=='source_selection' and arm=='local' and seed==42")
            expect=np.stack([saved[(saved.file==r['file'])&(saved.origin==r['origin'])].sort_values('lead').mse for r in block['rows'][:4]])
            np.testing.assert_allclose(measured,expect,atol=3e-9,rtol=.0002)
            proof[task]=dict(frames=len(f),windows=len(w),max_frame_mse_difference=float(abs(measured-expect).max()),
                        parameters=sum(p.numel() for p in runner.net.parameters()))
            with tempfile.TemporaryDirectory() as tmp:
                q=Path(tmp)
                np.save(q/'x.npy',x[0].cpu().numpy())
                subprocess.run([sys.executable,str(ROOT/'wave_forecast.py'),str(q/'x.npy'),str(q/'out.npy'),'--task',task],check=True)
                np.testing.assert_array_equal(np.load(q/'out.npy'),runner(x[:1])[0].cpu().numpy())
            for arm in ARMS:
                for seed in (42,7,109):
                    log=pd.read_csv(ROOT/f'{task}_{arm}_{seed}_train.csv.gz')
                    if arm!='fixed':
                        assert log.motion_grad.max()>0
                    ck=torch.load(ROOT/f'{task}_{arm}_{seed}.pt')
                    assert abs(log.loc[ck['step'],'val']-log.val.min())<1e-12
        trans=Forecast('transfer','local',42)
        x=block['x'][:4].cuda()
        y=block['y'][:4].cuda()
        mse=(trans(x)-y).square().mean((1,3,4)).cpu().numpy()
        frames=pd.read_csv(ROOT/'transfer_frames.csv.gz').query("split=='source_selection' and arm=='local' and seed==42")
        expected=np.stack([frames[(frames.file==r['file'])&(frames.origin==r['origin'])].sort_values('lead').mse for r in block['rows'][:4]])
        np.testing.assert_allclose(mse,expected,atol=3e-9,rtol=.0002)
        proof['transfer']={'max_frame_mse_difference':float(abs(expected-mse).max()),'trainable':sum(p.numel() for p in trans.net.parameters())}
        # Deliberately hand-counted timing diagnostic: one timely hit, one late, one false alarm, one miss.
        t=torch.tensor([2,4,1,6]).view(1,1,1,4)
        y=torch.tensor([2,1,6,3]).view_as(t)
        stats=counts(t,y,torch.ones(1,1,1,1,4,dtype=torch.bool),5)
        assert [stats[k].item() for k in ('timely','true_events','alarms','both')]==[1,3,3,2]
    e=pd.read_csv(ROOT/'event_energy.csv.gz')
    np.testing.assert_allclose(e.fixed-e.local,e.alignment-e.energy,atol=6e-10)
    np.testing.assert_allclose(e.groupby(['task','split','file','origin','seed']).fraction.sum(),1,atol=1e-6)
    for p in ROOT.glob('*_mse.png'):
        width,height=Image.open(p).size
        assert width*2==height*5
    proof['inputs']={k:dict(cache=v['cache'],split=v['split'],windows=len(v['rows'])) for k,v in manifest['splits'].items()}
    proof['parent']='35284f4bbe712c029587b079ac89be38b8890c5d'
    proof['backbone']=file_hash(CHECKPOINT)
    proof['strong_direct']=file_hash(WEIGHTS/'direct_long_42_best.pt')
    proof['normalization']=file_hash(WEIGHTS/'normalization.pt')
    proof['sampler']=manifest['sampler']
    proof['checkpoints']={p.name:file_hash(p) for p in sorted(ROOT.glob('*.pt'))}
    (ROOT/'verification.json').write_text(json.dumps(proof,indent=2,sort_keys=True)+'\n')
    print('Pass: real prefix and future CLI replays, original trajectories, frame aggregates, event accounting.')
if __name__=='__main__':
    main()
