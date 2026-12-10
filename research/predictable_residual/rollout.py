"""Separate 180-frame closed-loop transfer using pre-frozen direct checkpoints."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from research.residual_research.aggregate import paired
from research.structured_residual.core import Native, SOURCE_PROTOCOL
from .protocol import checksums, methods
from .train import ARMS, SEEDS

STARTS = (0, 200, 400, 600)
WINDOWS = 9
ROLES = ('M0','M1','M2','M5','M5_native_feedback')


@torch.no_grad()
def evaluate(raw, cache, run, output):
    output.mkdir(parents=True,exist_ok=True)
    lock=json.loads((run/'freeze.json').read_text())
    if lock['checksums'] != checksums(cache,run):
        raise ValueError('Freeze changed after direct replay')
    arms = [lock['M5']] if lock['M5'] in ARMS else []
    candidates=methods(cache,run,arms,'cuda')
    bbone=Native()
    records=json.loads(SOURCE_PROTOCOL.read_text())['records']['test']
    coverage=json.loads((output/'coverage.json').read_text())
    import hashlib
    known={row['file']:row['source']['downsampled_sha256'] for row in coverage}
    rows=[]
    for record in records:
        with h5py.File(raw/record['file'],'r') as h:
            fields=np.stack([h[k][:,::2,::2] for k in ('u','v')])
        if hashlib.sha256(fields.tobytes()).hexdigest()!=known[record['file']]:
            raise ValueError(f'Trajectory changed: {record["file"]}')
        complete=[s for s in STARTS if s+20*(WINDOWS+1)<=len(fields[0])]
        if len(complete)!=len(STARTS):
            raise ValueError(f'Incomplete registered 180-frame origins: {record["file"]}')
        observed=torch.as_tensor(np.stack([fields[:,s:s+20] for s in complete]),device='cuda').float()
        forecasts=[(role,seed) for role in ROLES for seed in (SEEDS[:1] if role=='M0' else SEEDS)]
        dynamic = [key for key in forecasts if key[0]!='M5_native_feedback']
        history={key:observed.clone() for key in dynamic}
        predictions, margins = {},{}
        for window in range(WINDOWS):
            packed=torch.cat(tuple(history[key] for key in dynamic),0)
            base=torch.cat([bbone(x) for x in packed.split(16)],0)
            native_base=base[:len(complete)]
            native_input=history[('M0',SEEDS[0])]
            cache_outputs=dict(zip(dynamic,base.split(len(complete))))
            # Each branch receives only its previous forecast or the Native branch forecast.
            # Targets are sliced only after all nine forecast windows have been emitted.
            for key in forecasts:
                role,seed=key
                if role=='M0':
                    b=native_base
                    h=native_input
                    c=torch.zeros_like(b)
                elif role=='M5_native_feedback':
                    b=native_base
                    h=native_input
                    c=candidates[seed][lock['M5']](h,b)
                else:
                    b=cache_outputs[key]
                    h=history[key]
                    c=candidates[seed][lock['M5'] if role=='M5' else role](h,b)
                published=b+c
                if role!='M5_native_feedback':
                    history[key]=published
                predictions.setdefault(key,[]).append(published)
                margins.setdefault(key,[]).append(c)
        truth=torch.as_tensor(np.stack([fields[:,s+20:s+200] for s in complete]),device='cuda').float()
        for (role,seed) in forecasts:
            y=torch.cat(predictions[(role,seed)],2)
            c=torch.cat(margins[(role,seed)],2)
            terms=torch.stack(((y-truth).square(), y.square(), truth.square(),y-truth,c.square())).mean((-2,-1)).cpu()
            for idx,start in enumerate(complete):
                for lead in range(180):
                    for channel in range(2):
                        values=terms[:,idx,channel,lead].tolist()
                        rows.append(dict(file=record['file'],group=record['group'],aoa=record['aoa'],
                                         arm=role,seed=seed,start=start,lead=lead+1,window=lead//20+1,
                                         channel='uv'[channel],mse=values[0],velocity_energy=values[1],
                                         true_energy=values[2],bias=values[3],Q=values[4]))
        print(record['file'],len(complete),flush=True)
    out=pd.DataFrame(rows)
    out.to_csv(output/'autonomous_180.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    aligned=out.groupby(['file','arm','window']).mse.mean().unstack('arm')
    summaries=[]
    for arm in ROLES[1:]:
        for window in (0,*range(1,WINDOWS+1)):
            scores=(aligned.groupby('file').mean() if window==0 else aligned.xs(window,level='window'))
            aa,bb=scores.M0.to_numpy(),scores[arm].to_numpy()
            gain,lo,hi=paired(aa,bb)
            summaries.append(dict(arm=arm,window=window,mse=bb.mean(),native_mse=aa.mean(),
                                  gain_pct=gain,lower95=lo,upper95=hi,better_tracks=int((bb<aa).sum())))
    pd.DataFrame(summaries).to_csv(output/'autonomous_paired.csv',index=False)
    seeded = out.groupby(['arm','seed','file','window']).mse.mean().reset_index()
    native = seeded.query('arm == "M0"')
    seed_rows = []
    for (arm,seed), model in seeded.query('arm != "M0"').groupby(['arm','seed']):
        for window in (0,*range(1,WINDOWS+1)):
            a,b = [(part if window==0 else part[part.window==window]).groupby('file').mse.mean()
                   for part in (native,model)]
            gain,lo,hi = paired(a.to_numpy(),b.to_numpy())
            seed_rows.append(dict(arm=arm,seed=seed,window=window,mse=b.mean(),gain_pct=gain,
                                  lower95=lo,upper95=hi,better_tracks=int((b<a).sum())))
    pd.DataFrame(seed_rows).to_csv(output/'autonomous_seeds.csv',index=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('raw','cache','run','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    evaluate(args.raw,args.cache,args.run,args.output)


if __name__=='__main__':
    main()
