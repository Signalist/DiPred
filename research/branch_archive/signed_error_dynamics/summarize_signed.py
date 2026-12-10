import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from signed_model import ROOT
from source_model import ROOT as PREVIOUS

def main():
    w=pd.read_csv(ROOT/'windows.csv.gz')
    f=pd.read_csv(ROOT/'frames.csv.gz')
    # The linear competitor has an identical run in the frozen parent cache.
    old=ROOT.parent/'residual_state_20x20'/'results'
    lin=pd.read_csv(old/'windows.csv.gz').query("arm=='linear'")
    lf=pd.read_csv(old/'lead_raw.csv.gz').query("arm=='linear'")
    w=pd.concat([w,lin],ignore_index=True)
    f=pd.concat([f,lf],ignore_index=True)
    keys=['split','file','arm','seed']
    cols=['mse','mean_field','within','first','early','late','lag1','lag4','fluct_corr','pred_fluct','true_fluct']
    files=w.groupby(keys)[cols].mean().reset_index()
    files.to_csv(ROOT/'trajectory_seed.csv',index=False)
    by=files.groupby(keys[:-1])[cols].mean()
    means=by.groupby(['split','arm']).mean()
    means.to_csv(ROOT/'performance.csv')
    pairs=[]
    for role,rows in by.groupby(level='split'):
        frame=rows.droplevel('split')
        rng=np.random.default_rng(281)
        n=len(frame.index.unique('file'))
        ids=rng.integers(n,size=(5000,n))
        for name,a in frame.groupby(level='arm'):
            for ref in ('native','simple','direct','linear','joint','fixed_phase','envelope','moving_phase','phase_fir','phase_driven','phase_driven_source_only'):
                if ref==name or ref not in frame.index.get_level_values('arm'): continue
                aa=a.droplevel('arm').sort_index()
                bb=frame.xs(ref,level='arm').reindex(aa.index)
                for metric in ('mse','within','late','first'):
                    x,y=aa[metric].to_numpy(),bb[metric].to_numpy()
                    gain=100*(1-x.mean()/y.mean())
                    low,high=np.percentile(100*(1-x[ids].mean(1)/y[ids].mean(1)),[2.5,97.5])
                    pairs.append(dict(split=role,arm=name,ref=ref,metric=metric,gain=gain,lo=low,hi=high,better=sum(x<y),n=n))
    pd.DataFrame(pairs).to_csv(ROOT/'paired.csv',index=False)
    mcols=['mse','error_power','alignment','energy','net','cos','sign','prior_sign','hot','variance_hot','top_energy','up_net','down_net','up_mse0','down_mse0','up_sign','down_sign','flip_weight','flip_correct','flip_prior','flip_fraction']
    lead=f.groupby(['split','arm','lead','file'])[mcols].mean().groupby(['split','arm','lead']).mean().reset_index()
    lead.to_csv(ROOT/'leads.csv',index=False)
    lead['segment']=pd.cut(lead.lead,[0,1,5,10,20],labels=['1','2-5','6-10','11-20'])
    segments=lead.groupby(['split','arm','segment'],observed=True)[mcols].mean()
    segments.to_csv(ROOT/'segments.csv')
    for role,df in lead.groupby('split'):
        curves=df.pivot(index='lead',columns='arm',values='mse')
        for prop in ('mse','gain'):
            ax=plt.subplots(figsize=(10,4))[1]
            for a in ('native','simple','direct','moving_phase','fixed_phase','phase_fir','phase_driven'):
                vals=curves[a]*1e6 if prop=='mse' else (1-curves[a]/curves.native)*100
                ax.plot(curves.index,vals,'o-',markersize=2,label=a)
            ax.set(xlim=(1,20),xticks=[1,4,8,12,16,20],xlabel='Forecast lead',ylabel=('Physical MSE × 10⁶' if prop=='mse' else 'MSE reduction vs Native (%)'),title=role)
            ax.legend(fontsize=8,ncol=4)
            ax.figure.tight_layout()
            ax.figure.savefig(ROOT/f'{role}_{prop}.png',dpi=150)
            plt.close(ax.figure)
    case=pd.read_csv(ROOT/'case.csv.gz').query("arm=='moving_phase' and seed==42").sort_values('lead')
    fig,ax=plt.subplots(2,1,figsize=(10,5),sharex=True)
    ax[0].plot(case.lead,case.truth,'.-',label='Measured u')
    ax[0].plot(case.lead,case.direct,'.-',label='Frozen direct')
    ax[0].legend()
    ax[0].set(ylabel='Velocity',title=f"{case.file.iloc[0]} · origin {case.origin.iloc[0]} · (y,x)=({case.y.iloc[0]},{case.x.iloc[0]})")
    ax[1].axhline(0,color='0.7')
    ax[1].plot(case.lead,case.error,'.-',label='Required correction')
    ax[1].plot(case.lead,case.estimate,'.-',label='Moving-phase estimate')
    ax[1].set(xlabel='Forecast lead',ylabel='Signed velocity correction',xticks=[1,4,8,12,16,20])
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(ROOT/'case.png',dpi=150)
    plt.close(fig)
    cov=pd.read_csv(ROOT/'history_covariates.csv.gz').groupby(['split','file']).mean(numeric_only=True)
    cutoff=cov.loc['fit'].coherence.median()
    prev=pd.read_csv(PREVIOUS/'trajectory_seed.csv')
    table=prev.groupby(['split','file','model']).mse.mean().unstack()
    cov['old_current']=table.local_current
    cov['old_combined']=table.local_combined
    cov['old_gain']=100*(1-cov.old_combined/cov.old_current)
    cov['moving_gain']=100*(1-by.xs('moving_phase',level='arm').mse/by.xs('fixed_phase',level='arm').mse)
    cov['above_training_median']=cov.coherence>=cutoff
    cov.to_csv(ROOT/'regimes.csv')
    cov.groupby(['split','above_training_median']).mean(numeric_only=True).to_csv(ROOT/'regime_summary.csv')
    print('Train coherence cutoff',cutoff,'files',len(cov),flush=True)
if __name__=='__main__':
    main()
