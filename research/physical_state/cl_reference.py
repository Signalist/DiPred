"""Re-issue the independently confirmed CL models from a pinned checkout at exactly the TS origins."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import torch

PIN='d121e8fed003eff4642035b2b9f5353d2c5247ca'


def child(root,folder,proto):
    # Keep CL's model, normalization and SimpleRes imports together in an isolated interpreter.
    sys.path.insert(0,str(root))
    from research.temporal_residual.deploy import Predictor
    uv=torch.from_numpy(np.load(folder/'windows.npy'))
    for seed in (42,7,109):
        net=Predictor('unobserved' if proto=='A' else 'lttta',seed)
        fields=[]
        for chunk in uv.split(5):
            x=chunk[:,:,:20]
            if proto=='A':
                pred=net(x)
            else:
                net.reset(x)
                chunks=[]
                for j in range(9):
                    chunks.append(net.issue())
                    net.score_and_reveal(chunk[:,:,20*j+20:20*j+40])
                pred=torch.cat(chunks,2)
            fields.append(pred.cpu())
        np.save(folder/f'{seed}.npy',torch.cat(fields).numpy())


def main(root):
    from .data import ROLES,read_cases
    from .score import Scores
    if subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()!=PIN:
        raise ValueError('Use a detached checkout of '+PIN)
    for role in ROLES:
        uv,rows=read_cases(role)
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            np.save(folder/'windows.npy',uv.numpy())
            for proto in ('A','B'):
                env=os.environ.copy()
                env['PYTHONPATH']=str(root)+os.pathsep+str(Path(__file__).resolve().parents[3]/'Forecast/Runtime/.deps')
                subprocess.run([sys.executable,__file__,str(root),'--child',str(folder),proto],
                               cwd=root,env=env,check=True)
                results=Scores(rows)
                for seed in (42,7,109):
                    preds=torch.from_numpy(np.load(folder/f'{seed}.npy'))
                    for i in range(0,len(uv),5):
                        chunk=uv[i:i+5].cuda()
                        for j in range(9):
                            sl=slice(20*j,20*j+20)
                            results.add(i,j,'CL-'+str(seed),preds[i:i+5,:,sl].cuda(),chunk[:,:,20*j+20:20*j+40],chunk[:,:,:20])
                results.save(f'cl-{role}-{proto}')
                print('CL',role,proto,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--child',nargs=2)
    args=ap.parse_args()
    if args.child:
        child(args.root.resolve(),Path(args.child[0]),args.child[1])
    else:
        main(args.root.resolve())
