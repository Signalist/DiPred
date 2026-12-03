"""Replay the public NumPy interface at both cache batch size and batch one."""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from state_data import HERE, OUT, UNIT, acquire, dump, unpack
from fit_state import load_split, normalize, restored
from state_forecast import Forecaster

@torch.inference_mode()
def main():
    data=load_split('source_selection')
    engine=Forecaster('k1',42)
    stats=engine.stats
    info=[]
    with tempfile.TemporaryDirectory() as temp:
        folder=Path(temp)
        for n in [4,1]:
            cpu=data['x'][:n]
            prefix=cpu.cuda()
            np.save(folder/'prefix.npy',(cpu[0] if n==1 else cpu).numpy())
            subprocess.run([sys.executable,str(HERE/'state_forecast.py'),str(folder/'prefix.npy'),
                str(folder/'pred.npy'),'--arm','k1','--seed','42'],check=True)
            arr=np.load(folder/'pred.npy',allow_pickle=False)
            forecast=torch.as_tensor(arr[None] if n==1 else arr,device='cuda')
            live,calls=engine(prefix)
            assert calls==4*n
            torch.testing.assert_close(forecast,live,rtol=0.,atol=0.)
            b=data['b'][:n].cuda()
            variant=engine.native(prefix)
            raw,signals,_,_=acquire(engine.native,prefix)
            torch.testing.assert_close(raw,variant,rtol=0.,atol=0.)
            f=normalize({'f':data['f'][:n]},stats)
            frozen=b+UNIT*unpack(engine.direct(f)[0])+UNIT*unpack(engine.branch(f)[0])
            if n==4:
                torch.testing.assert_close(forecast,frozen,atol=2.e-7,rtol=0.)
            y=data['y'][:n].cuda()
            cache_mse=(frozen-y).square().mean().item()
            live_mse=(live-y).square().mean().item()
            info.append(dict(batch=n,entry_shape=list(arr.shape),calls=calls,
                public_cli_vs_live_max=(forecast-live).abs().max().item(),
                native_live_vs_cache4_max=(raw-b).abs().max().item(),
                features_live_vs_cache4_max=(signals-data['f'][:n].cuda()).abs().max().item(),
                forecast_vs_cache4_max=(live-frozen).abs().max().item(),cache_mse=cache_mse,live_mse=live_mse))
    dump(OUT/'cli.json',dict(arm='k1',seed=42,origins=data['rows'][:4],comparisons=info))
    print(info)
if __name__=='__main__':
    main()

