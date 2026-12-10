import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ROOT

def aggregate(name,keys,cols):
    d=pd.read_csv(ROOT/(name+'.csv.gz'))
    f=d.groupby(keys+['file'])[cols].mean()
    return f,f.groupby(keys).mean()

def main():
    w=pd.read_csv(ROOT/'windows.csv.gz')
    cols=list(w.columns[w.columns.get_loc('mse'):])
    s=w.groupby(['split','arm','file','seed'])[cols].mean()
    s.to_csv(ROOT/'trajectory_seed.csv')
    files=s.groupby(['split','arm','file']).mean()
    files.groupby(['split','arm']).mean().to_csv(ROOT/'performance.csv')
    leadcols=['mse','alignment','base','power']
    _,lead=aggregate('frames',['split','arm','lead'],leadcols)
    lead.to_csv(ROOT/'leads.csv')
    windows,pairs=[],[]
    for role,g in files.groupby(level='split'):
        pivot=g.droplevel('split').unstack('arm')
        ids=np.random.default_rng(281).integers(len(pivot),size=(5000,len(pivot)))
        for ref in ['native','strong','simple','linear','direct','wide','mt','mix_zero','mix_ce','rep_history','rep_plus_history','rep_plus_fixed','moving_phase','local_wave']:
            for arm in pivot.mse:
                if ref==arm:continue
                for metric in ['mse','first12','last8','within']:
                    a,b=pivot[metric][arm].to_numpy(),pivot[metric][ref].to_numpy()
                    gain=100*(1-a.mean()/b.mean())
                    lo,hi=np.percentile(100*(1-a[ids].mean(1)/b[ids].mean(1)),[2.5,97.5])
                    pairs.append(dict(split=role,arm=arm,ref=ref,metric=metric,gain=gain,low=lo,high=hi,n=len(a),wins=int(sum(a<b))))
        curve=lead.loc[role].mse.unstack('arm')
        for m in ['mse','gain']:
            fig,ax=plt.subplots(figsize=(10,4))
            for arm in ['native','simple','strong','direct','mt','mix_zero','mix_ce','mix_cond']:
                y=1e6*curve[arm] if m=='mse' else 100*(1-curve[arm]/curve.native)
                ax.plot(curve.index,y,'.-',label=arm)
            ax.set(xlim=(1,20),xlabel='Forecast lead',ylabel='Physical MSE × 10⁶' if m=='mse' else 'MSE reduction vs Native (%)',title=role)
            ax.legend(ncol=4,fontsize=8)
            fig.tight_layout()
            fig.savefig(ROOT/f'{role}_{m}.png',dpi=140)
            plt.close(fig)
    pd.DataFrame(pairs).to_csv(ROOT/'paired.csv',index=False)
    for name,keys,cols in [
        ('complement',['split','arm'],['mse_v','mse_w','alignment','power','net','calibrated_mse']),
        ('state_energy',['split','state'],['fraction','energy']),
        ('probabilities',['split','arm'],['nll','brier','significant_brier','correct_energy','outer_energy','pred_outer','actual_outer']),
        ('oracle',['split','arm','intervention'],['base','mse','power']),
        ('legal_controls',['split','arm','intervention'],['base','mse','power']),
        ('first_entry',['split','arm'],['nll','event_brier','observed','alarm','within_one'])]:
        f,m=aggregate(name,keys,cols)
        if name=='probabilities':m['energy_sign_hit']=m.correct_energy/m.outer_energy
        if name=='state_energy':m['energy_share']=m.energy/m.groupby(level='split').energy.transform('sum')
        if name in ('oracle','legal_controls'):m['gain']=100*(1-m.mse/m.base)
        if name=='first_entry':m['timely_f1']=2*m.within_one/(m.observed+m.alarm)
        if name=='complement':
            m['calibrated_gain']=100*(1-m.calibrated_mse/m.mse_v)
            f.to_csv(ROOT/'complement_files.csv')
        m.to_csv(ROOT/(name+'_means.csv'))
if __name__=='__main__':
    main()
