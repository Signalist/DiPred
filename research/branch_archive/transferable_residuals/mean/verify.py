"""Check frozen identities, source protocol, raw trajectories and replayed estimator units."""
import hashlib
import json
import pandas as pd
from mean_model import HERE,restore,torch
from common import load
from law import Law
from fit_state import device
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    device();d=load('source_selection');info=json.loads((HERE.parents[1]/'reference_error_states'/'inputs.json').read_text())
    fit={v['re'] for v in info['fit']['rows']};src={v['re'] for v in d['rows']};assert not fit&src
    x=d['z'][:2].cuda();e=d['e'][:2].cuda();s=Law('separable').scale(x)
    raw=pd.read_csv(HERE/'mean_windows.csv.gz',dtype={'step':str})
    weights={}
    for seed in (42,43,44):
        step='selected' if seed==42 else 2250
        p=HERE/f'standard_{seed}_{step}.pt'
        ck=torch.load(p,map_location='cpu');assert ck['step']==2250
        m=restore('standard',seed,step)
        y=m.location(x,s)
        meas=(y-e).square().flatten(1).mean(1).detach().cpu().numpy()
        v=raw.query('model=="standard" and step=="2250" and seed==@seed').iloc[:2].mse.to_numpy()
        assert abs(meas-v).max()<1e-9
        weights[str(seed)]=sha(p)
    (HERE/'freeze.json').write_text(json.dumps(dict(training_steps=2250,seeds=weights,input_protocol='X,b,v -> z,s -> v+m',
          source_conditions=sorted(src),fit_conditions=sorted(fit),source_cache=info['source_selection']['cache'],
          fit_cache=info['fit']['cache'],max_replay_tolerance=1e-9),indent=2)+'\n')
if __name__=='__main__':main()
