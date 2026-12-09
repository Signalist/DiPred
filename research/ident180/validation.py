"""Replay equivalence with the parent, seed sensitivity and paired temporal component data."""
from .common import *
from research.transfer180.summarize import paired

def verify_parent(task):
    fresh=pd.read_csv(RESULTS/'outer'/task/'receipts.csv.gz')
    old=pd.read_csv(PARENT/'results'/task/'receipts.csv.gz')
    mapping={'native':'native','simple72':'simple72'}
    if task=='A':mapping.update({'A2-spectral':'A2-spectral','anchor72':'anchor72','direct_open':'direct_open'})
    else:mapping.update({'readout_cum':'readout_cum','B3_original':'B3-spatial-online','patch72':'patch72',
                    'last':'readout_last','prefix':'readout_prefix','window':'readout_window','frozen':'readout_frozen'})
    out=[]
    for n,ref in mapping.items():
        keys=['file','start','k','seed'];cols=['h','b','z']
        a=fresh[fresh.arm==n].set_index(keys)[cols].sort_index()
        b=old[old.arm==ref].set_index(keys)[cols].sort_index()
        assert len(a)==len(b)==len(rows('outer'))*9*3 and a.index.equals(b.index)
        counts=(a==b).sum().to_dict()
        out.append(dict(task=task,arm=n,parent=ref,blocks=len(a),**counts))
        if n in (REF[task],'native','simple72','anchor72','patch72','last','frozen','prefix','window','direct_open','B3_original'):
            assert min(counts.values())==len(a),(n,counts)
    return out
def verification():
    out=[]
    for task in 'AB':out.extend(verify_parent(task))
    pd.DataFrame(out).to_csv(RESULTS/'parent-replay.csv',index=False)
    for stage in ('outer','numerical'):
        for task in 'AB':
            d=RESULTS/stage/task;df=pd.read_csv(d/'trajectory-seed.csv.gz')
            per=df.groupby(['seed','domain','arm']).mse.mean().unstack('arm')
            ratio=per.div(per[REF[task]],axis=0)
            ratio.to_csv(d/'seed-domain-ratios.csv')
            ratio[ratio.index.get_level_values('domain').isin(DOMAINS)].groupby('seed').mean().T.to_csv(d/'seed-J.csv')
        d=RESULTS/stage/'A'
        receipts=pd.read_csv(d/'receipts.csv.gz')
        comparison=receipts[receipts.arm.isin(['fit_full','anchor72'])].pivot(index=['file','start','seed','k'],columns='arm',values='z')
        assert comparison.fit_full.eq(comparison.anchor72).all()
        save(d/'matched-retraining.json',dict(full_matches_anchor72=len(comparison),bitwise=True))
        table=pd.read_csv(d/'full-horizon-modes.csv.gz')
        contrasts=[('fit_mean','fit_zero'),('fit_full','fit_mean'),('fit_shuffle','fit_full'),('fit_mean','fit_global'),
            ('fit_edge','fit_zero'),('fit_interior','fit_zero'),('state_mean','state_current'),('state_order','state_mean'),
            ('mask_mean','anchor72'),('mask_shuffle','anchor72')]
        result=[]
        for quantity in ('temporal_mean','dynamic','increment','cycles_1_3','cycles_4_15','cycles_16_90'):
            files=table.groupby(['domain','file','arm'])[quantity].mean().unstack('arm')
            for a,b in contrasts:
                result.extend(dict(arm=a,control=b,quantity=quantity,**r) for r in paired(files,a,b))
        pd.DataFrame(result).to_csv(d/'mode-contrasts.csv',index=False)
if __name__=='__main__':verification()
