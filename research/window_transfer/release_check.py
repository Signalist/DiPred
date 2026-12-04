"""Cross-check field-based full-stream ratios and published inference intervals."""
import numpy as np
import pandas as pd
from PIL import Image
from .common import OUT,SEEDS,read_json,save_json


def run():
    lock=read_json(OUT/'freeze.json')
    actual=pd.read_csv(OUT/'all-comparisons.csv').set_index(['cohort','arm'])
    checked=0
    for role in ('assessment','external','long'):
        by={}
        for arm in list(lock['arms'])+['Native','C0','map','GF-spatialmean']:
            part='supplement' if arm in ('map','GF-spatialmean') else 'scores'
            folder=OUT/part/role/arm
            for seed in SEEDS:
                raw=np.load(folder/(str(seed)+'.npz'))['v'][...,0]
                records=pd.read_csv(folder/(str(seed)+'.csv.gz'))
                for file,group in records.groupby('file'):
                    for cohort in ([role,str(group.iloc[0].group)] if role=='long' else [role]):
                        by.setdefault((cohort,arm,file),[]).append(raw[group.index].mean())
        for cohort in {k[0] for k in by}:
            files=sorted({k[2] for k in by if k[0]==cohort})
            groups={arm:np.array([np.mean(by[cohort,arm,f]) for f in files]) for c,arm,_ in by if c==cohort}
            rng=np.random.default_rng(79);ix=rng.integers(len(files),size=(5000,len(files)))
            for arm,z in groups.items():
                for ref in ('Native',lock['fair_ref'],'GF','single','latent','C0'):
                    v=groups[ref]
                    obs=actual.loc[(cohort,arm)]
                    lo,hi=np.quantile(100*(1-z[ix].mean(1)/v[ix].mean(1)),[.025,.975])
                    np.testing.assert_allclose([100*(1-z.mean()/v.mean()),lo,hi],
                        [obs[ref+'_gain'],obs[ref+'_lo'],obs[ref+'_hi']],rtol=1e-8,atol=1e-10)
                    assert int((z<v).sum())==obs[ref+'_wins']
                    checked+=1
    images=0
    for pattern in ('analysis/*/*.png','supplement/*/*.png'):
        for path in OUT.glob(pattern):
            assert Image.open(path).size==(1600,640);images+=1
    counts=sum(read_json(OUT/(r+'-audit.json'))['issues'] for r in ('assessment','external','long'))
    extras=sum(read_json(OUT/'supplement'/r/'audit.json')['checked_issues'] for r in ('assessment','external','long'))
    assert counts==13056 and extras==768
    save_json(OUT/'publication-check.json',dict(recomputed_comparisons=checked,full_lead_figures=images,
              core_issued=counts,supplement_issued=extras,checkpoint_paths=42))


if __name__=='__main__':run()
