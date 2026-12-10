"""Absolute MSE and signed correction benefit in fit-fixed scale quintiles, no clipping."""
import numpy as np
import pandas as pd
from mean_model import HERE,restore,torch
from common import load
from fit_state import device,probability
from law import Law

@torch.inference_mode()
def main():
    device();law=Law('separable')
    d=load('fit');z=d['z'].cuda()
    scales=torch.cat([law.scale(x) for x in z.split(12)])
    # Equal original file weights when sampling the fit reference CDF.
    rng=np.random.default_rng(2068)
    rows=rng.choice(len(z),120000,p=probability(d['rows']))
    coordinates=rng.integers(0,scales[0].numel(),size=len(rows))
    thresholds=torch.quantile(scales.flatten(1)[rows,coordinates],scales.new_tensor([.2,.4,.6,.8]))
    vals=[]
    models={k:restore(k,42,2400) for k in ['physical','standard']}
    for role in ['fit','source_selection']:
        data=d if role=='fit' else load(role)
        zz=data['z'].cuda()
        ss=scales if role=='fit' else torch.cat([law.scale(x) for x in zz.split(12)])
        for j in range(0,len(zz),8):
            meta=data['rows'][j:j+8];x=zz[j:j+8];s=ss[j:j+8];e=data['e'][j:j+8].cuda()
            bands=torch.bucketize(s,thresholds)
            for label,net in models.items():
                shift=net.location(x,s)
                for k in range(5):
                    take=bands==k
                    weight=take.float().flatten(1).mean(1)
                    acc=lambda y:(y*take).flatten(1).mean(1)
                    data_block=torch.stack([weight,acc(e.square()),acc((shift-e).square()),
                             acc(2*shift*e),acc(shift.square()),acc((shift-e).square()/s.square())],1).cpu().tolist()
                    for r,stats in zip(meta,data_block):
                        vals.append(dict(role=role,model=label,bin=k+1,**r,**dict(zip(
                            ['fraction','base_mass','mse_mass','alignment_mass','correction_power_mass','standardized_loss_mass'],stats))))
    out=pd.DataFrame(vals);out.to_csv(HERE/'risk_band_windows.csv.gz',index=False)
    by=out.groupby(['role','model','bin','file']).mean(numeric_only=True).groupby(level=[0,1,2]).mean()
    by['gain_mass']=by.base_mass-by.mse_mass
    by['inside_bin_mse_gain_pct']=100*(1-by.mse_mass/by.base_mass)
    by.to_csv(HERE/'risk_band_summary.csv')
    pd.DataFrame(dict(quantile=[.2,.4,.6,.8],physical_scale=thresholds.cpu().numpy())).to_csv(HERE/'risk_thresholds.csv',index=False)
if __name__=='__main__':main()
