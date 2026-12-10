"""File-paired physical results, explicit original-content sensitivity and exact twenty-lead plots."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parent
MET=['mse','mean_field','dynamic','lag1','lag4','fluctuation','target_fluctuation','fluct_corr','energy','dot']
SOURCE=['source_selection','sim_validation','valid']
PLOT={'native':'DiPred','simple_refit':'SimpleRes (refit)','strong_direct':'Direct','plain_no_update':'Plain neural','affine':'Frozen affine','spatial_signed_42':'Signed','spatial_absolute_42':'Magnitude','spatial_none_42':'No image'}

def known(role):
    if role in ('sim_validation','confirmation','replication'):
        d=json.loads((ROOT/f'{role}_lineage.json').read_text());return {(r['domain'],r['file']) for r in d['files'] if not r['unique']},'v5 full-frame content index; sim validation already filtered at cache boundary' if role=='sim_validation' else 'v5 full-frame content index'
    if role.startswith('well_'):
        f=pd.read_csv(BASE/'cohorts/well_cross_file.csv');rm=f[(f.phase==role[5:])&(f.projected_equal>=5)];return set(zip(['numerical_periodic_shear']*len(rm),rm.file)), 'full selected shear-member velocity audit'
    if role=='convection':
        f=pd.read_csv(BASE/'cohorts/rayleigh/cohort_files.csv');return {('numerical_rayleigh_benard',r.file) for _,r in f[~f.content_unique].iterrows()},'full convection-member velocity audit'
    if role=='valid':return set(),'original pre-fit expanded-source content screening; excluded recordings absent from issued tensors'
    if role=='seoul':return set(),'one parent measurement archive'
    return set(),'equal original files within this role; exact scored-window content audit below, prior full raw trajectories not available here'

def plot(lead,stem):
    pivot=lead.pivot(index='lead',columns='arm',values='mse');assert list(pivot.index)==list(range(1,21))
    names={k:v for k,v in PLOT.items() if k in pivot}
    for arm in pivot:
        if arm.startswith('spatial_signed_') and arm not in names:names[arm]='Signed, seed '+arm.rsplit('_',1)[-1]
    for label in ('mse','native_gain'):
        fig,ax=plt.subplots(figsize=(10,4),layout='constrained');data=pivot if label=='mse' else 100*(1-pivot.div(pivot.native,axis=0))
        for name,title in names.items():ax.plot(data.index,data[name],label=title,lw=2 if name=='spatial_signed_42' else 1.2,marker='o',ms=2.1)
        ax.set(xlabel='Forecast lead (frames)',ylabel='Physical velocity MSE' if label=='mse' else 'MSE reduction vs DiPred (%)',xticks=[1,4,8,12,16,20],xlim=(.8,20.2));ax.legend(ncol=4,frameon=False,fontsize=8);ax.grid(axis='y',alpha=.2);fig.savefig(HERE/f'{stem}_{label}.png',dpi=130);plt.close(fig)

def run(tag,plot_roles):
    files=[];summary=[];curve=[];sensitivity=[];paired=[]
    for path in sorted(HERE.glob(f'*_{tag}_leads.csv.gz')):
        role=path.name.split('_'+tag+'_leads')[0];d=pd.read_csv(path);ids=pd.read_csv(HERE/f'{role}_{tag}_identity.csv.gz');ex,note=known(role)
        duplicate_rows=[];covered={}
        for key,g in ids.groupby(['domain','file'],sort=False):
            # Full observed and target 20-frame digests; repeated windows within one trajectory never remove their parent.
            seq=frozenset(zip(g.x_sha,g.y_sha));k=(key[0],seq)
            if k in covered:duplicate_rows.append(key)
            else:covered[k]=key
        excludes=ex|set(duplicate_rows);ks=['domain','file','origin','rate','arm'];ks+=['member'] if 'member'in d and d.member.notna().all() else []
        assert set(d.groupby(ks).size().unique())=={20};sensitivity.append(dict(role=role,windows=len(ids),domain_files=ids[['domain','file']].drop_duplicates().shape[0],sensitivity_omits=json.dumps(sorted(excludes)),audit=note,identical_window_groups=json.dumps(duplicate_rows)))
        for scope,frame in [('registered',d),('content_sensitivity',d[[k not in excludes for k in zip(d.domain,d.file)]])]:
            count=frame.groupby(['domain','file','arm'],as_index=False)[MET].mean()
            for label,sel in [('first',frame.lead==1),('early5',frame.lead<=5),('late5',frame.lead>15)]: count=count.merge(frame[sel].groupby(['domain','file','arm']).mse.mean().rename(label).reset_index(),on=['domain','file','arm'],validate='one_to_one')
            met=MET+['first','early5','late5'];count['net_vs_affine']=2*count['dot']-count.energy;count['role']=role;count['scope']=scope;files.append(count)
            for dom,g in count.groupby('domain'):
                q=g.groupby('arm',as_index=False)[met+['net_vs_affine']].mean();q['nfiles']=g.file.nunique();q['role']=role;q['scope']=scope;q['domain']=dom;summary.append(q)
                cc=frame[frame.domain==dom].groupby(['file','lead','arm']).mse.mean().groupby(['lead','arm']).mean().reset_index().assign(domain=dom,role=role,scope=scope);curve.append(cc)
                if scope=='content_sensitivity' and role in plot_roles:plot(cc,role+'_'+dom)
                tab=g.pivot(index='file',columns='arm',values='mse')
                candidates=[k for k in tab if k.startswith('spatial_signed_')];ix=np.random.default_rng(4021).integers(len(tab),size=(4000,len(tab)))
                for cand in candidates:
                    for ref in tab:
                        if ref==cand:continue
                        a,b=tab[cand].to_numpy(),tab[ref].to_numpy();q=100*(1-a[ix].mean(1)/b[ix].mean(1));lo,hi=(np.quantile(q,[.025,.975]) if len(tab)>1 else [np.nan,np.nan]);paired.append(dict(role=role,scope=scope,domain=dom,candidate=cand,reference=ref,files=len(a),win=int((a<b).sum()),gain_percent=100*(1-a.mean()/b.mean()),lo=lo,hi=hi))
    for name,parts in [('file_scores',files),('domain_scores',summary),('lead_scores',curve)]:pd.concat(parts,ignore_index=True).to_csv(HERE/(name+'_'+tag+'.csv.gz'),index=False)
    pd.DataFrame(sensitivity).to_csv(HERE/('content_'+tag+'.csv'),index=False);pd.DataFrame(paired).to_csv(HERE/('paired_'+tag+'.csv.gz'),index=False)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--tag',default='base1200');ap.add_argument('--plot-roles',nargs='*',default=['source_selection','sim_validation','valid','well_confirmation','well_replication','seoul','convection','confirmation','replication']);cfg=ap.parse_args();run(cfg.tag,cfg.plot_roles)
