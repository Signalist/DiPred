"""Compare matched-input ablation on each arm's 200-frame closed loop."""
import numpy as np
import pandas as pd
from geometry import ROOT


def main():
    folder=ROOT/'gain_control'
    f=pd.read_csv(folder/'leads.csv.gz')
    f['lead']=20*(f.window-1)+f.lead_in_window
    full=f.query("mode=='full'")
    ref=pd.read_csv(ROOT/'rollout200/frames.csv.gz').query("arm=='gain'")
    keys=['split','file','origin','seed','lead']
    replay=full.merge(ref,on=keys,validate='one_to_one')
    assert len(replay)==len(full)==len(ref)
    np.testing.assert_allclose(replay.mse_x,replay.mse_y,rtol=.0001,atol=1e-9)
    ref_mse=pd.read_csv(ROOT/'rollout200/means.csv').query("arm=='direct'").set_index('split').mse
    rows=[]
    for split,g in f.groupby('split'):
        means=g.groupby(['file','mode']).mean(numeric_only=True)
        mse=means.mse.unstack()
        a,b=mse['full'].to_numpy(),mse.controls.to_numpy()
        ids=np.random.default_rng(381).integers(len(a),size=(5000,len(a)))
        ci=np.percentile(100*(1-a[ids].mean(1)/b[ids].mean(1)),[2.5,97.5])
        rows.append(dict(split=split,files=len(a),full=a.mean(),restricted=b.mean(),full_vs_restricted=100*(1-a.mean()/b.mean()),
                         lo=ci[0],hi=ci[1],better=(a<b).sum(),restricted_vs_direct=100*(1-b.mean()/ref_mse[split]),
                         relative_wave_energy_full=means.relative_wave_energy.unstack()['full'].mean(),
                         relative_wave_energy_controls=means.relative_wave_energy.unstack().controls.mean()))
    pd.DataFrame(rows).to_csv(folder/'comparison.csv',index=False)
if __name__=='__main__':
    main()
