"""Frozen-checkpoint validation on the complement of the four corrector splits."""
import hashlib
import json

import h5py
import numpy as np
import pandas as pd
import torch
from flow import RAW
from state_data import OUT
from geometry import ROOT
from forecast import Forecast


@torch.inference_mode()
def main():
    manifest=json.loads((OUT/'cache.json').read_text())
    known={row['file'] for role in manifest['splits'].values() for row in role['rows']}
    files=sorted(path for path in RAW.glob('*.h5') if path.name not in known)
    folder=ROOT/'extra_files'
    folder.mkdir(exist_ok=True)
    inputs=[]
    rows=[]
    lead_rows=[]
    for path in files:
        with h5py.File(path) as f:
            for start in sorted({0,len(f['u'])-220}):
                assert start>=0
                a=np.stack([f[k][start:start+220,::2,::2] for k in ('u','v')]).astype('float32')
                assert a.shape==(2,220,32,64) and np.isfinite(a).all()
                inputs.append(a)
                rows.append(dict(file=path.name,origin=start,sha256=hashlib.sha256(a.tobytes()).hexdigest()))
    pd.DataFrame(rows).to_csv(folder/'inputs.csv',index=False)
    for arm in ('native','simple','direct','shift','gain'):
        for seed in ((42,7,109) if arm in ('gain','shift') else (42,)):
            engine=Forecast(arm,seed)
            for i in range(0,len(rows),4):
                raw=torch.tensor(np.stack(inputs[i:i+4]),device='cuda')
                value=engine(raw[:,:,:20].contiguous(),windows=10)
                mse=(value-raw[:,:,20:]).square().mean((1,3,4)).cpu().numpy()
                for record,seq in zip(rows[i:i+4],mse):
                    lead_rows.extend((record['file'],record['origin'],arm,seed,t+1,v) for t,v in enumerate(seq))
            print(arm,seed,flush=True)
    frame=pd.DataFrame(lead_rows,columns=['file','origin','arm','seed','lead','mse'])
    frame.to_csv(folder/'frames.csv.gz',index=False)
    summarize(folder,frame)


def summarize(folder,frame):
    table=[]
    for name,g in [('first_window',frame[frame.lead<=20]),('all_200',frame),('windows_2_10',frame[frame.lead>20])]:
        by=g.groupby(['file','arm']).mse.mean().unstack()
        for arm in ('gain','shift'):
            for ref in ('native','simple','direct'):
                pair=by[[arm,ref]]
                table.append(dict(period=name,arm=arm,ref=ref,mse=pair[arm].mean(),ref_mse=pair[ref].mean(),
                                  gain=100*(1-pair[arm].mean()/pair[ref].mean()),better=(pair[arm]<pair[ref]).sum(),n=len(by)))
    pd.DataFrame(table).to_csv(folder/'comparison.csv',index=False)
    # The 5025 and 19050 groups were historically used for calibration. The two
    # remaining files have different provenance and must not count as two new tests.
    groups=frame.assign(group=frame.file.str.split('_').str[0])
    by=groups.groupby(['group','file','arm']).mse.mean().unstack()
    by.to_csv(folder/'files.csv')
    by.groupby(level='group').mean().to_csv(folder/'groups.csv')
if __name__=='__main__':
    main()
