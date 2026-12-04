"""Verify archive bytes, held-file separation, scoring axes and numerical identities."""
import hashlib
import tarfile
import numpy as np
import pandas as pd
from PIL import Image
from .score import ROLES,BASELINES,check_lock
from .train import HERE,OUT,PRIOR,CFG,read_json,save_json


def verify():
    check_lock()
    old=read_json(OUT/"freeze-before-export-fix.json")
    current=read_json(OUT/"freeze.json")
    assert old['weights']==current['weights'] and old['registration']==current['registration']
    assert {k for k in old['code'] if old['code'][k]!=current['code'][k]}=={'score.py'}
    with tarfile.open(OUT/"models.tar.gz") as archive:
        assert len(archive.getmembers())==48
        for member in archive:
            sha=hashlib.sha256(archive.extractfile(member).read()).hexdigest()
            assert sha==current['weights']['history_defect/results/'+member.name]
    checks=[]
    for proto,roles in dict(**ROLES,long=['selection','assessment']).items():
        folder=OUT/proto
        files={}
        for role in roles:
            t=pd.read_csv(folder/(role+'-raw.csv.gz'))
            assert np.isfinite(t[['before','mse','direction','energy']]).all().all()
            np.testing.assert_allclose(t.before-t.mse,t.direction-t.energy,atol=2e-13,rtol=1e-7)
            assert not t.duplicated(['arm','seed','file','start','channel','lead']).any()
            nlead=200 if proto=='long' else 20
            n=t.groupby(['arm','seed','file','start','channel']).size()
            assert (n==nlead).all() and set(t.lead)==set(range(1,nlead+1))
            files[role]=set(t.file)
            assert set(t.channel)=={'u','v'}
            assert t.groupby('file').start.nunique().nunique()==1
            cases=t[['file','start']].drop_duplicates()
            for arm,r in t.groupby('arm'):
                seeds={0} if arm=='Native' else set(CFG['seeds'])
                assert set(r.seed)==seeds and len(r)==len(seeds)*nlead*2*len(cases)
            checks.append(dict(protocol=proto,role=role,files=len(files[role]),windows=len(cases),rows=len(t)))
        for i,a in enumerate(roles):
            for b in roles[i+1:]:
                assert files[a].isdisjoint(files[b]),(proto,a,b)
        if proto!='long':
            t=pd.read_csv(folder/'summary.csv')
            s=pd.read_csv(PRIOR/proto/'summary.csv')
            shared=t.merge(s,on=['role','arm','channel'],suffixes=('_new','_old'))
            assert set(shared.arm)==set(BASELINES+['Native'])
            np.testing.assert_allclose(shared.mse_new,shared.mse_old,rtol=1e-8,atol=1e-14)
            diag=pd.read_csv(folder/'persistence-paired.csv')
            values=diag[diag.ref=='Native'].pivot(index='role',columns='arm',values='gain')
            np.testing.assert_allclose(values['pull-component']+values['orthogonal-component'],values['Response-physical'],atol=1e-7)
        else:
            t=pd.read_csv(folder/'seeds.csv')
            for (_,seed),part in t[t.seed!=0].groupby(['role','seed']):
                x=part.set_index('arm')
                for arm in ('Response-physical','SimpleRes-physical'):
                    np.testing.assert_allclose(x.loc[arm+'-inherited','net']+x.loc[arm+'-immediate','net'],x.loc[arm+'-closed','net'],atol=1e-12)
    for p in (OUT/'figures').glob('*-*.png'):
        with Image.open(p) as img:
            assert img.size==(1600,640)
    save_json(OUT/'verification.json',dict(panels=checks,archived_checkpoints=48,common_baseline_relative_tolerance=1e-8,
        passing=['training and weights freeze','physical energy identity','per-seed and lead coverage','file disjointness within protocol',
                 'full physical curves 1600x640','persistence orthogonal decomposition','closed-loop inherited plus immediate decomposition']))
    print('Verified',len(checks),'panels and 48 archived checkpoints.')


if __name__=='__main__':
    verify()
