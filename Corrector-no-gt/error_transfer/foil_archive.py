"""Register archive file identities from metadata and score at the source model's physical time step."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
import torch.nn.functional as F

from flow import PROTOCOL
from long_piv.io_data import REAL, id_key, inventory
from long_piv import correction as historical
from .components import components
from .data import ROOT
from .metrics import record
from .paired_results import summarize
from .posterior_rollout import Airfoil, FieldPath, FourierBase, baseline, checkpoint, inputs
from wake_audit.evaluate import configure

REGISTRY = ROOT/'results/foil_archive_records.json'
HORIZON = 960


def design():
    if REGISTRY.exists():
        raise FileExistsError(REGISTRY)
    home = ROOT.parent
    original = json.loads(PROTOCOL.read_text())['records']
    source_re = {r['re'] for data in original.values() for r in data}
    old = json.loads((home/'long_piv/results/freeze.json').read_text())
    studies = [old['cohorts']['foil'], json.loads((home/'conditional_rollout/results/roles.json').read_text())['new_foil']]
    old_files = {r['file'] for study in studies for r in study}
    meta = inventory('foil')  # reads names, dimensions and time coordinates only
    candidates = {}
    for file, item in meta.items():
        re, angle = id_key(file)
        if file in old_files or min(abs(re-s) for s in source_re)<100:
            continue
        stride = int(round(.02/item['dt']))
        if stride<1 or abs(stride*item['dt']-.02)>1.e-6 or (20+HORIZON-1)*stride>=item['dims'][0]:
            continue
        row = dict(file=file,re=re,angle=angle,stride=stride,start=0,**item)
        candidates.setdefault(re,[]).append(row)
    selected=[]
    for i,re in enumerate(sorted(candidates)):
        target=5*(i%5)
        selected.append(min(candidates[re], key=lambda r:(abs(r['angle']-target),r['angle'],r['file'])))
    if not selected:
        raise ValueError('no eligible archive record')
    registry=dict(revision=old['realpde_hf_revision'],records=selected,excluded_previously_named_files=len(old_files),
                  horizon=HORIZON,nominal_dt=.02,
                  history='These file identifiers are absent from the long_piv and conditional_rollout foil confirmation lists. Their Reynolds groups have appeared in historical work. Other projects may have used the public records. This round has not inspected the selected velocities.',
                  selection='One unused file per available nominal Re at least 100 away from each original NACA physical Re. Cycle target angles 0,5,10,15,20 in increasing Re and select the nearest available angle. Match the original .02 s cadence and use area averaging to 32x64.')
    with REGISTRY.open('x') as f:
        json.dump(registry,f,indent=2)
        f.write('\n')
    print('Registered',len(selected),'files for transfer with matched physical cadence.',flush=True)


def part(row, first, count):
    with pa.memory_map(str(REAL/'foil/hf_dataset/real'/row['path'])) as source:
        opts=pa.ipc.IpcReadOptions(included_fields=[0,1,2])
        stream=pa.ipc.open_stream(source,options=opts)
        for _ in range(row['batch']+1):
            batch=stream.read_next_batch()
        i=row['row']
        assert batch['sim_id'][i].as_py()==row['file']
        fields=[]
        for channel in ('u','v'):
            arr=batch[channel]
            _,off,values=arr.buffers()
            dtype='<i8' if pa.types.is_large_binary(arr.type) else '<i4'
            left,right=np.frombuffer(off,dtype=dtype)[arr.offset+i:arr.offset+i+2]
            source_array=np.frombuffer(values.slice(int(left),int(right-left)),dtype='<f4').reshape(row['dims'])
            start,step=first*row['stride'],row['stride']
            selected=np.ascontiguousarray(source_array[start:start+step*count:step],dtype='f4')
            assert len(selected)==count and np.isfinite(selected).all()
            fields.append(selected)
    raw=torch.from_numpy(np.stack(fields))
    return F.interpolate(raw,size=(32,64),mode='area').unsqueeze(0).cuda()


@torch.inference_mode()
def run(receipt):
    registered=json.loads(REGISTRY.read_text())
    conditions=registered['records']
    basis=torch.load(ROOT/'weights/gain_bank_dipred.pt',map_location='cuda')['basis'][:,:2].contiguous()
    primary,control=receipt['primary'],receipt['comparator']
    arms=[primary,control,'minus__'+primary,'prior_after_first__'+primary,'native','flat']
    digests=[]
    for op in ['dipred','foil_fno']:
        base=FieldPath('dipred') if op=='dipred' else FourierBase(42)
        sources=inputs()
        standard=historical.load('naca',42) if op=='foil_fno' else None
        modes=arms+(['previous_plus'] if op=='foil_fno' else [])
        models={n:Airfoil(base,sources,n) for n in modes if n not in ('native','flat','previous_plus')}
        weights={n:torch.load(checkpoint(n.split('__')[-1],42),map_location='cuda')['w'] for n in models}
        out={n:[] for n in modes}
        d='foil_archive_'+op
        for r in conditions:
            x=part(r,0,20)
            predicted={}
            for n in modes:
                v=models[n].forecast(x,HORIZON,weights[n]) if n in models else baseline(base,x,HORIZON,n,standard)
                if not torch.isfinite(v).all():
                    raise FloatingPointError((r['file'],n))
                predicted[n]=v
            y=part(r,20,HORIZON)
            if op=='dipred':
                digests.append(dict(file=r['file'],prefix=hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest(),
                                    future=hashlib.sha256(y.cpu().numpy().tobytes()).hexdigest()))
            for n,v in predicted.items():
                arm=n if n not in models else 'posterior_'+n
                for t in range(0,HORIZON,20):
                    yp,vp=y[:,:,t:t+20],v[:,:,t:t+20]
                    record(out[n],d,42,'transfer',arm,[r],t,vp,yp)
                    out[n][-1].update(components(x,yp,vp,basis,y[:,:,t-1] if t else x[:,:,-1],v[:,:,t-1] if t else x[:,:,-1])[0])
        tag=f'{d}_transfer_{HORIZON}_matched_dt_b42_c42_s42'
        for n,rows in out.items():
            df=pd.DataFrame(rows)
            assert len(df)==len(conditions)*HORIZON//20
            df.to_csv(ROOT/'results/matched'/f'{tag}_{df.arm.iloc[0]}.csv.gz',index=False)
        summarize(d,'transfer',HORIZON,'matched_dt',42,42,42,'posterior_'+primary)
        print('Scored external archive',op,len(conditions),flush=True)
    (ROOT/'results/foil_archive_digests.json').write_text(json.dumps(digests,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['design','score'])
    args=p.parse_args()
    if args.task=='design':
        design()
    else:
        from .foil_receipt import verify
        configure('cuda')
        run(verify())
