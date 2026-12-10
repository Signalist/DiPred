"""Retrospective scalar source calibration, and isolated destination-only ceilings."""
import json
import numpy as np
import pandas as pd
from risk_data import HERE


def main():
    out=[];files=[]
    for path in sorted(HERE.glob('clean_rotations_*_mix.csv.gz')):
        frame=pd.read_csv(path)
        for (seed,fold,mode),z in frame.groupby(['seed','fold','mode']):
            ref=json.loads((HERE/f'clean_{fold}_reference.json').read_text())
            fit=z[z.status=='seen'].groupby(['domain','file'])[['dot','energy']].mean().groupby('domain').mean()
            units=pd.Series(ref['validation_history_mse'])
            alpha=float(np.clip((fit['dot']/units).mean()/(fit.energy/units).mean(),0,1))
            dest=z[z.status=='held'].copy()
            avg=dest.groupby('file')[['history_mse','full_mse','dot','energy']].mean().mean()
            privileged=float(np.clip(avg['dot']/avg.energy,0,1))
            one=(dest['dot']/dest.energy.clip(lower=1e-18)).clip(0,1)
            for k,s in [('seen_global',alpha),('hindsight_group',privileged),('hindsight_window',one)]:
                dest[k]=dest.history_mse-2*s*dest['dot']+s*s*dest.energy
            per=dest.groupby('file')[['history_mse','full_mse','seen_global','hindsight_group','hindsight_window']].mean()
            files.append(per.reset_index().assign(seed=seed,fold=fold,mode=mode))
            out.append(dict(seed=seed,fold=fold,mode=mode,alpha_seen=alpha,alpha_destination_oracle=privileged,
                    full_better_file_fraction=(per.full_mse<per.history_mse).mean(),**per.mean().to_dict()))
    pd.DataFrame(out).to_csv(HERE/'seen_calibrated_mix.csv',index=False)
    pd.concat(files).to_csv(HERE/'mix_file_scores.csv.gz',index=False)


if __name__=='__main__':
    main()
