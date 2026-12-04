"""Check alignment across legacy decomposition, fresh scored fields and trajectory summaries."""
import json
import numpy as np
import pandas as pd
from PIL import Image
from .common import *
from .metrics import PARTS
from research.window_transfer.verify import fieldhash


def run():
    a=w.read_json(OUT/'A0-freeze.json');lock=w.read_json(OUT/'freeze.json')
    r=w.read_json(OUT/'registry.json');assert len(r['pairs'])==56 and len(r['library'])==79
    assert all(v['donor']['t0']==v['target']['t0'] for v in r['pairs'].values())
    for v in r['pairs'].values():
        assert v['donor']['group']==v['target']['group'] and v['donor']['source'] in ('reference','fit')
        assert (v['donor']['grid']==v['target']['grid'])==v['grid_exact']
    audits=[w.read_json(OUT/(phase+'-'+role+'-audit.json')) for phase in ('A0','A1') for role in ROLES]
    total=sum(a['records'] for a in audits);legacy=sum(a['prior_exact'] for a in audits)
    t=pd.read_csv(OUT/'analysis/issue-channel-band.csv.gz');assert len(t)==total*2*len(BANDS)
    ancestry=0
    for role in ROLES:
        decomp=pd.read_csv(OUT/('decomp-'+role+'.csv.gz'))
        for seed in SEEDS:
            loc=OUT/'attribution'/role/(str(seed)+'.npz')
            with np.load(loc) as f:
                for i,(name,start) in enumerate(zip(f['files'],f['starts'])):
                    d=decomp[(decomp.file==name)&(decomp.k==start//200)&(decomp.seed==seed)&(decomp.band=='all')].sort_values('ch')
                    av=f['v'][i].mean(1)
                    np.testing.assert_allclose(av[:,5],d.net_mean,rtol=1e-8,atol=2e-13)
                    np.testing.assert_allclose(av[:,4],d.net_var,rtol=1e-8,atol=2e-13)
                    np.testing.assert_allclose(av[:,6],0,atol=2e-13)
                    ancestry+=1
        m=t[(t.arm=='map')&t.cohort.isin(decomp.cohort.unique())]
        keys=['file','seed','k','band','ch']
        c=m.merge(decomp,on=keys,suffixes=('_new','_prior'),validate='one_to_one')
        assert len(c)==len(decomp)
        np.testing.assert_allclose(c.mse_new,c.mse_prior,rtol=2e-9,atol=2e-13)
    pics=list((OUT/'analysis').glob('*.png'))
    assert len(pics)==12 and all(Image.open(p).size==(1400,560) for p in pics)
    p=OUT/'example';ex=w.read_json(p/'index.json')
    for k,sha in ex['issued'].items():
        with np.load(p/(k+'.npz')) as f:assert fieldhash(f['issued'])==sha
    assert ancestry==672 and len(t.cohort.unique())==6 and len(t.file.unique())==56
    assert total==(len(t.arm.unique()))*672
    w.save_json(OUT/'release.json',dict(verified_records=total,archived_exact=legacy,channel_band_rows=len(t),
      checked_200_frame_decompositions=ancestry,checked_nonoverlapping_sources=56,
      independent_numpy_spectra=sum(a['numpy_fft_decompositions'] for a in audits),
      method_count=t.arm.nunique(),cohorts=sorted(t.cohort.unique()),fit_count=len(a['weights']),figures=len(pics)))
    print('verified',total,legacy,ancestry,flush=True)


if __name__=='__main__':run()
