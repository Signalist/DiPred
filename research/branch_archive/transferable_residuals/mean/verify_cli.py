"""Replay the default command from its parent on a real physical source window."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from mean_model import HERE,torch
from fit_state import load_split
def main():
    raw=load_split('source_selection')
    checkpoint=torch.load(HERE/'standard_42_selected.pt',map_location='cpu')
    assert checkpoint['step']==2250
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        obs=Path(temp)/'observed.npy'
        out=Path(temp)/'output.npy'
        np.save(obs,raw['x'][0].numpy())
        env={k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','DIPRED_MEAN_CLI_READY','DIPRED_SOURCE_ROOT')}
        subprocess.run([sys.executable,'mean/issue_mean.py',str(obs),str(out)],cwd=HERE.parent,check=True,env=env)
        prediction=np.load(out,allow_pickle=False)
        assert prediction.shape==(1,2,20,32,64) and np.isfinite(prediction).all()
        mse=float(np.mean((prediction[0]-raw['y'][0].numpy())**2))
    (HERE/'default_cli_check.json').write_text(json.dumps(dict(command='python mean/issue_mean.py observed.npy output.npy',
        shape=list(prediction.shape),seed=42,checkpoint='standard_42_selected.pt',verified_step=checkpoint['step'],
        weight_sha256=hashlib.sha256((HERE/'standard_42_selected.pt').read_bytes()).hexdigest(),mse=mse),indent=2)+'\n')
if __name__=='__main__':main()
