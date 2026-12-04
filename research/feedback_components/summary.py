"""Compact tables for the scientific questions, with the underlying units and baselines."""
import pandas as pd
import numpy as np
from .common import *
from .analyze import compare,STAGES
from .metrics import PARTS,SPEC


def curves():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    arms=w.read_json(OUT/'A0-freeze.json')['arms']
    fig,axes=plt.subplots(3,3,figsize=(12,8),sharex=True)
    for a,ax in zip(arms,axes.flat):
        for seed in SEEDS:
            rec=w.read_json(OUT/'fits'/a/str(seed)/'fit.json')
            points=rec['curve'];line=ax.plot([r['epoch'] for r in points],[1e4*r['mse'] for r in points],lw=1.25,label=str(seed))[0]
            best=points[rec['selected']];ax.scatter(best['epoch'],1e4*best['mse'],color=line.get_color(),s=15)
        ax.set_title(a);ax.grid(alpha=.15)
    axes[0,0].legend(fontsize=8)
    fig.text(.015,.5,'Validation physical MSE × 10⁴',rotation=90,va='center')
    fig.text(.5,.016,'Complete training epochs',ha='center')
    fig.tight_layout(rect=(.04,.035,1,1));fig.savefig(OUT/'learning-curves.png',dpi=120);plt.close(fig)


def run():
    curves()
    dest=OUT/'analysis'
    raw=pd.concat([pd.read_csv(f) for f in sorted(OUT.glob('decomp-*.csv.gz'))])
    rows=[]
    for stage,ks in STAGES.items():
        q=raw[raw.k.isin(ks)].groupby(['cohort','band','file'],as_index=False)[PARTS].mean()
        r=q.groupby(['cohort','band'],as_index=False)[PARTS].mean().assign(stage=stage)
        r['raw_mean_share']=r.raw_mean/(r.raw_mean+r.raw_var)
        r['base_mean_share']=r.base_mean/r.ref_mse
        r['gain_mean_share']=r.net_mean/(r.net_mean+r.net_var).replace(0,np.nan)
        r['motion_cos']=r.motion_dot/np.sqrt(r.motion_truth*r.motion_pred)
        r['motion_energy_ratio']=r.motion_pred/r.motion_truth
        rows.append(r)
    pd.concat(rows).to_csv(dest/'map-components.csv',index=False)
    t=pd.read_csv(dest/'trajectory.csv.gz')
    t=t[(t.band=='all')&(t.stage=='full')]
    spec=[];diagnostics=[]
    for dom,data in t.groupby('cohort'):
        for metric in SPEC+['step_mse']:
            wide=data.pivot(index='file',columns='arm',values=metric)
            spec.extend(compare(wide,[('map','C0'),('constant','map'),('Dmean','map'),('Dfull','map'),('Dfull','Dmean'),
                                       ('online_both','map')],dict(cohort=dom,metric=metric)))
        for a,q in data.groupby('arm'):
            r=q[PARTS].mean()
            diagnostics.append(dict(cohort=dom,arm=a,mu_net=r.net_mean,var_net=r.net_var,dyn_direction=r.dir_var,
                                    dyn_energy=r.delta_var,mu_direction=r.dir_mean,mu_energy=r.delta_mean,
                                    motion_cos=r.motion_dot/np.sqrt(r.motion_pred*r.motion_truth) if r.motion_pred>0 else np.nan,
                                    motion_power=r.motion_pred/r.motion_truth,fluctuation_power=r.forecast_var/r.truth_var,
                                    centered_skill_vs_constant=100*(1-r.target_var/r.truth_var),
                                    fluctuation_cos=(r.truth_var+r.forecast_var-r.target_var)/(2*np.sqrt(r.truth_var*r.forecast_var)) if r.forecast_var>0 else np.nan))
    pd.DataFrame(spec).to_csv(dest/'frequency-paired.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(dest/'direction-motion.csv',index=False)
    registry=w.read_json(OUT/'registry.json')['pairs'];donors=[]
    for p in sorted((OUT/'scores'/'A0').glob('*/42/*.csv.gz')):
        t=pd.read_csv(p)
        for r in t[(t.arm=='matched')&(t.k>0)].itertuples():
            g=registry[r.file];donors.append(dict(cohort=r.cohort,file=r.file,k=r.k,target_re=g['target']['re'],
               donor_re=g['donor']['re'],control_delta=g['param_delta'],log_re=g['log_re_ratio'],
               exact_grid=g['grid_exact'],source=r.source,own=r.own_rms_map,donor=r.rms_map,ratio=r.rms_map/r.own_rms_map))
    pd.DataFrame(donors).to_csv(dest/'matching.csv',index=False)


if __name__=='__main__':run()
