"""Aggregate affine identities, counterfactuals, energy, lag and support/query gain transfer."""
from .probe import *
from research.feedback_components.analyze import compare

def run():
    out=OUT/'analysis';out.mkdir(exist_ok=True);path=OUT/'attribution'
    bands=pd.concat([pd.read_csv(p) for p in path.glob('*-bands.csv.gz')]);ids=pd.concat([pd.read_csv(p) for p in path.glob('*-identity.csv.gz')])
    assert ids.role.nunique()==8 and len(bands)==len(ids)*25
    keys=['cohort','file','seed','k','arm','ch'];q=bands[bands.band=='all']
    a=q[q.case=='map'][keys+['pred_energy','truth_energy','direction']].merge(ids,on=keys,validate='one_to_one')
    a['gain_regret']=a.pred_energy*(a.a-a.oracle_gain)**2
    a['map_gain_regret']=a.pred_energy*(1-a.oracle_gain)**2
    a['pred_gain_benefit']=a.map_gain_regret-a.gain_regret
    wide=q.pivot(index=keys,columns='case',values='var_mse')
    a=a.merge((wide['map']-wide['full']).rename('observed_gain_benefit').reset_index(),on=keys,validate='one_to_one')
    assert abs(a.pred_gain_benefit-a.observed_gain_benefit).max()<1e-8
    a['negative']=a.a<0;a['compressed']=(a.a>=0)&(a.a<1);a['expanded']=a.a>1;a['near_zero']=abs(a.a)<.1
    a['lag_unchanged']=a.lag_issued==a.lag_map
    a=a.sort_values(['cohort','file','seed','arm','ch','k'])
    a['previous_oracle']=a.groupby(['cohort','file','seed','arm','ch']).oracle_gain.shift()
    a.to_csv(out/'gain-transfers.csv.gz',index=False)
    co=[]
    for (g,arm,ch),m in a[a.k>0].groupby(['cohort','arm','ch']):
        f=m.groupby('file')[['a','negative','compressed','expanded','near_zero','lag_unchanged','oracle_gain','direction','pred_gain_benefit','gain_regret']].mean().mean()
        co.append(dict(cohort=g,arm=arm,ch=ch,**f.to_dict(),minimum=m.a.min(),p10=m.a.quantile(.1),median=m.a.median(),p90=m.a.quantile(.9),
                       maximum=m.a.max(),gain_change_abs=(m.a-m.previous_a).abs().mean(),paired_oracle_corr=m.oracle_gain.corr(m.previous_oracle),
                       a_oracle_corr=m.a.corr(m.oracle_gain),ratio_energy=m.pred_energy.mean()/m.truth_energy.mean()))
    pd.DataFrame(co).to_csv(out/'gain-summary.csv',index=False)
    vals=['mse','mean_mse','var_mse','step_mse','pred_energy','truth_energy','direction','internal_step_mse','boundary_mse']
    summary=[];shares=[]
    for stage,sub in [('full',bands),('cold',bands[bands.k==0]),('post',bands[bands.k>0])]:
        f=sub.groupby(['cohort','band','file','arm','case','ch'])[vals].mean()
        summary.append(f.groupby(['cohort','band','arm','case','ch']).mean().assign(stage=stage))
        v=f.reset_index();v=v[v.band=='all'].groupby(['cohort','arm','file','case'])[vals].mean().reset_index()
        for (domain,arm),dd in v.groupby(['cohort','arm']):
            tab=dd.pivot(index='file',columns='case',values='mse')
            absmean=tab['map']-tab.meanCF;absvar=tab['map']-tab.gainCF;total=tab['map']-tab.full
            np.testing.assert_allclose(absmean+absvar,total,atol=1e-13,rtol=1e-8)
            draw=np.random.default_rng(79).integers(len(tab),size=(5000,len(tab)))
            tm=total.to_numpy()[draw].mean(1);mu=absmean.to_numpy()[draw].mean(1)
            frac=np.divide(mu,tm,out=np.full_like(tm,np.nan),where=abs(tm)>1e-16)
            ci=np.quantile(frac[np.isfinite(frac)],[.025,.975]) if np.isfinite(frac).any() else (np.nan,np.nan)
            shares.append(dict(cohort=domain,arm=arm,stage=stage,files=len(tab),base=tab['map'].mean(),full=tab.full.mean(),
                       meanCF=tab.meanCF.mean(),gainCF=tab.gainCF.mean(),zeroCF=tab.zeroCF.mean(),mean_abs=absmean.mean(),var_abs=absvar.mean(),
                       mean_pp=100*absmean.mean()/tab['map'].mean(),var_pp=100*absvar.mean()/tab['map'].mean(),
                       mean_share=absmean.mean()/total.mean() if abs(total.mean())>1e-16 else np.nan,share_lo=ci[0],share_hi=ci[1]))
    pd.concat(summary).to_csv(out/'counterfactual-summary.csv.gz');pd.DataFrame(shares).to_csv(out/'attribution.csv',index=False)
    diagnostic=[]
    for role in ('fit',)+ROLES:
        m,stat=read((role,));oracle=predict(m,stat,pinv(stat['G'],stat['h']))
        lock=w.read_json(OUT/'freeze.json');z=base_states(m,stat,lock)
        m['map']=stat['mse_map'];m['oracle']=oracle;m['legacy']=stat['mse_linear'];m['Flin']=predict(m,stat,z)
        diagnostic.append(m)
    pd.concat(diagnostic).to_csv(out/'linear-oracle.csv.gz',index=False)
    print('affine identity and four counterfactuals',len(ids),len(bands),flush=True)


if __name__=='__main__':run()
