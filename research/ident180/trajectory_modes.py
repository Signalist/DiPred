"""Full-trajectory temporal mean and dynamic attribution from the actual issued fields."""
import sys
from .common import *

def run(stage):
    fixed=load(HERE/'protocol/seal.json')['arms']['A'];out=[]
    targets=[]
    for row in rows(stage):
        obs=observe(row)
        targets.append(np.concatenate([host(obs.label(k))[0] for k in range(9)],axis=1))
    for name in fixed:
        for seed in SEEDS:
            f=CACHE/'measured'/stage/'A'/name/str(seed)/'fields.f32'
            archive=np.memmap(f,'f4','r').reshape(-1,9,2,2,20,32,64)
            for i,r in enumerate(rows(stage)):
                issue=archive[i,:,1].transpose(1,0,2,3,4).reshape(2,180,32,64)
                error=targets[i].astype('d')-issue
                power=np.abs(np.fft.rfft(error,axis=1)/180)**2
                power[:,1:-1]*=2
                spectra=power.mean((0,2,3));mean=spectra[0];dyn=spectra[1:].sum()
                assert np.isclose(mean+dyn,(error**2).mean(),rtol=1e-10)
                out.append(dict(arm=name,seed=seed,domain=r['domain'],file=r['file'],start=r['start'],
                                temporal_mean=mean,dynamic=dyn,cycles_1_3=spectra[1:4].sum(),cycles_4_15=spectra[4:16].sum(),
                                cycles_16_90=spectra[16:].sum(),increment=(np.diff(error,axis=1)**2).mean()))
    d=RESULTS/stage/'A';x=pd.DataFrame(out);x.to_csv(d/'full-horizon-modes.csv.gz',index=False)
    x.groupby(['domain','arm'])[['temporal_mean','dynamic','increment','cycles_1_3','cycles_4_15','cycles_16_90']].mean().to_csv(d/'full-horizon-domains.csv')
if __name__=='__main__':run(sys.argv[1])
