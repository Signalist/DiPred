"""File-paired source summaries, conditional utility skill, segment dependence and uncertainty."""
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from sv_paths import HERE

def compare(frame,which):
    role_groups=[]
    for r,rgroup in frame.groupby('role'):
        if which!='equal_sides' and which!=r:continue
        domains=[]
        for d,z in rgroup.groupby('domain'):
            v=z[['candidate','ref']].to_numpy();rng=np.random.default_rng(52314+sum(map(ord,r+d)));idx=rng.integers(0,len(z),(3000,len(z)))
            domains.append((v.mean(0),v[idx].mean(1)))
        role_groups.append((np.mean([a for a,_ in domains],0),np.mean([b for _,b in domains],0)))
    a,b=np.mean([p for p,_ in role_groups],0);u=np.mean([p for _,p in role_groups],0);bounds=np.quantile(100*(1-u[:,0]/u[:,1]),[.025,.975]);return dict(candidate=a,reference=b,gain=100*(1-a/b),lo=bounds[0],hi=bounds[1])

def main():
    d=pd.read_csv(HERE/'window_metrics.csv.gz');d['utility_sign_correct']=((d.utility_truth>0)==(d.utility_pred>0)).astype(float);d['surrogate_sign_correct']=((d.utility_truth>0)==(d.utility_base>0)).astype(float)
    prevalence=[]
    registered=d[(d.penalty==.03)&(d.segment=='full')].copy()
    registered['positive']=registered.utility_truth>0
    registered['pred_positive']=registered.utility_pred>0
    registered['hit']=registered.positive & registered.pred_positive
    registered['true_neg']=(~registered.positive) & (~registered.pred_positive)
    for (role,domain,arm),g in registered.groupby(['role','domain','arm']):
        z=g.groupby('file')[['positive','pred_positive','hit','true_neg']].mean().mean()
        prevalence.append(dict(role=role,domain=domain,arm=arm,positive=z.positive,pred_positive=z.pred_positive,
            TPR=z.hit/z.positive if z.positive else np.nan,TNR=z.true_neg/(1-z.positive) if z.positive<1 else np.nan))
    pd.DataFrame(prevalence).to_csv(HERE/'utility_prevalence.csv',index=False)
    metrics=['mse','affine','utility_error','utility_error_base','tile_utility_mse','surrogate_tile_mse','utility_sign_correct','surrogate_sign_correct','tile_routing_gain_vs_T','surrogate_gain_vs_T']
    ids=['penalty','arm','segment','role','domain','file'];files=d.groupby(ids)[metrics+['utility_pred','utility_truth','utility_base']].mean().reset_index()
    files.to_csv(HERE/'file_scores.csv.gz',index=False)
    dom=files.groupby(ids[:-1])[metrics].mean().reset_index();dom.to_csv(HERE/'domain_scores.csv',index=False)
    sides=dom.groupby(ids[:4])[metrics].mean().reset_index();allg=sides.groupby(ids[:3])[metrics].mean().reset_index().assign(role='equal_sides');pd.concat([sides,allg]).to_csv(HERE/'source_scores.csv',index=False)
    pairs=[];corr=[]
    for (pen,seg),raw in files.groupby(['penalty','segment']):
        ix=['role','domain','file'];u=raw[raw.arm=='native'].set_index(ix)
        for name,b in raw.groupby('arm'):
            if name=='native':continue
            b=b.set_index(ix)
            for metric in ('mse','utility_error','tile_utility_mse'):
                z=pd.concat((u[metric].rename('candidate'),b[metric].rename('ref')),axis=1).reset_index()
                for pop in ['equal_sides','source_selection','sim_validation']:pairs.append(dict(penalty=pen,segment=seg,control=name,metric=metric,population=pop,**compare(z,pop)))
        for (arm,r,domain),block in raw.groupby(['arm','role','domain']):
            corr.append(dict(arm=arm,penalty=pen,segment=seg,role=r,domain=domain,files=len(block),spearman=spearmanr(block.utility_truth,block.utility_pred)[0],surrogate_spearman=spearmanr(block.utility_truth,block.utility_base)[0]))
    pd.DataFrame(pairs).to_csv(HERE/'paired_intervals.csv',index=False);pd.DataFrame(corr).to_csv(HERE/'file_rank.csv',index=False)
if __name__=='__main__':main()
