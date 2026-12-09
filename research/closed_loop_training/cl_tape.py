"""Pinned independent CL-7 B issues. Only forecasts are persisted in a local cache."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import torch

PIN='d121e8fed003eff4642035b2b9f5353d2c5247ca'

def child(checkout,directory):
    sys.path.insert(0,str(checkout))
    from research.temporal_residual.deploy import Predictor
    seq=torch.from_numpy(np.load(directory/'uv.npy'))
    net=Predictor('lttta',7)
    chunks=[]
    for uv in seq.split(5):
        net.reset(uv[:,:,:20])
        fields=[]
        for j in range(9):
            fields.append(net.issue().cpu())
            net.score_and_reveal(uv[:,:,20*j+20:20*j+40])
        chunks.append(torch.stack(fields,1))
    torch.save(torch.cat(chunks),directory/'forecast.pt')

def tape(seq,rows):
    from .core import ROOT
    checkout=Path(os.environ.get('DIPRED_CL_CHECKOUT',ROOT/'.cache'/'physical-state-cl')).resolve()
    assert subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],text=True).strip()==PIN
    folder=ROOT/'.cache'/'closed-loop-training'
    folder.mkdir(exist_ok=True)
    key=hashlib.sha256((PIN+''.join(r.get('window_sha',r.get('sha256','')) for r in rows)).encode()).hexdigest()
    path=folder/('cl7-B-'+key+'.pt')
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            directory=Path(tmp)
            np.save(directory/'uv.npy',seq.numpy(),allow_pickle=False)
            env=os.environ.copy()
            env['PYTHONPATH']=str(checkout)+os.pathsep+str(ROOT.parent/'Forecast/Runtime/.deps')
            subprocess.run([sys.executable,__file__,str(checkout),str(directory)],cwd=checkout,env=env,check=True)
            (directory/'forecast.pt').replace(path)
    return torch.load(path,map_location='cpu')

if __name__=='__main__':child(Path(sys.argv[1]),Path(sys.argv[2]))
