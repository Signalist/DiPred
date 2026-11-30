"""Replay one prespecified measured record per facility in a separately exported source tree."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from scipy.io import loadmat
from reliability.backbone import configure
from .evaluate import System,predict
from .portable import verified
from .io_data import REAL,RESULTS
from .acquire import checksum,MD5


def westlake(row):
    file=REAL/'cylinder'/'hf_dataset'/'real'/row['path']
    with pa.memory_map(str(file)) as buf:
        stream=pa.ipc.open_stream(buf)
        for _ in range(row['batch']+1):
            bat=stream.read_next_batch()
        i=row['row']; assert bat['sim_id'][i].as_py()==row['file']
        t=np.frombuffer(bat['t'][i].as_buffer(),'<f8')[:820]
        assert np.allclose(np.diff(t),.005,rtol=1e-7)
        arrays=[np.frombuffer(bat[c][i].as_buffer(),'<f4').reshape(row['dims'])[:820] for c in ('u','v')]
        # Independent block average for the stored 64x128 grid.
        return np.stack([a.reshape(820,32,2,64,2).mean((2,4),dtype=np.float64).astype('f4') for a in arrays])


def water_tunnel(raw):
    assert checksum(raw,'md5')==MD5
    d=loadmat(raw,variable_names=['u','v','x','y'])
    axes=np.array([np.abs(np.diff(d['x'],axis=j)).mean() for j in range(2)])
    xaxis=int(axes.argmax())
    out=[]
    for key in ['u','v']:
        a=np.moveaxis(d[key][:,:,:820],-1,0)
        if xaxis==0:
            a=a.transpose(0,2,1)
        if np.diff(d['x'],axis=xaxis).mean()<0:
            a=a[:,:,::-1]
        if np.diff(d['y'],axis=1-xaxis).mean()<0:
            a=a[:,::-1,:]
        # Independent implementation of area/adaptive pooling including fractional-bin overlaps.
        h,w=a.shape[1:]
        z=np.empty((820,32,64),dtype='f4')
        for j in range(32):
            for k in range(64):
                tile=a[:,j*h//32:((j+1)*h+31)//32,k*w//64:((k+1)*w+63)//64]
                z[:,j,k]=tile.mean((1,2),dtype=np.float64)
        out.append(z)
    return np.stack(out)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--mat',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    sealed=verified()
    configure()
    results={}
    for dom in ('cylinder','shang'):
        row=sealed['cohorts'][dom][0]
        raw=westlake(row) if dom=='cylinder' else water_tunnel(args.mat)
        x=torch.from_numpy(raw[:,:20].copy())[None].cuda()
        y=raw[:,20:].astype(np.float64)
        model=System('fno_cylinder',42)
        released=predict(model,x)
        ref=pd.read_csv(args.reference/f'windows_{dom}_fno_cylinder_42.csv.gz')
        ref=ref[(ref.file==row['file'])&(ref.start==0)]
        results[dom]={}
        for arm in ('native','center','plus','minus','energy'):
            v=released[arm][0].numpy().astype(np.float64)
            score=((v-y)**2).reshape(2,40,20,32,64).mean((0,2,3,4))
            orig=ref[ref.arm==arm].sort_values('first').mse.to_numpy()
            assert len(score)==len(orig)==40
            absolute=np.abs(score-orig)
            rel=absolute/np.maximum(orig,1e-20)
            assert max(rel)<.005,(dom,arm,max(rel))
            results[dom][arm]=dict(windows=40,max_abs_delta=float(max(absolute)),max_relative_delta=float(max(rel)))
    args.out.write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    main()
