"""Cross-panel checks and a portable index for the local complete physical archive."""
import sys
import hashlib
from PIL import Image
from .core import *
from .package import weights
from research.window_transfer.verify import fieldhash


def archive():
    rows=[]
    for p in sorted(CACHE.rglob('*')):
        if p.is_file():
            rows.append(dict(path=str(p.relative_to(CACHE)),bytes=p.stat().st_size,sha256=w.digest(p)))
    pd.DataFrame(rows).to_csv(OUT/'cache-index.csv.gz',index=False)
    print(len(rows),'local files',sum(q['bytes'] for q in rows),'bytes',flush=True)


def audit():
    from .score import state_hash
    reg=w.read_json(OUT/'registry.json');lock=w.read_json(OUT/'freeze.json')
    for key,loc in [('protocol',HERE/'protocol.json'),('registry',OUT/'registry.json'),('learned',OUT/'learned.json'),
                    ('grid',OUT/'grid.json'),('upstream_reference',fc.OUT/'reference.json'),('upstream_online',fc.OUT/'freeze.json')]:
        assert w.digest(loc)==lock[key]
    weights('weights')
    roles={r:w.read_json(OUT/('scores-'+r+'-audit.json')) for r in ROLES}
    opt={r:w.read_json(OUT/('optimization-'+r+'-audit.json')) for r in ROLES}
    counts={r:roles[r]['verified']+opt[r]['verified'] for r in ROLES}
    assert sum(counts.values())==22464
    src=pd.read_csv(w.OUT/'sources.csv.gz')
    other={h for r in ROLES if r!='confirm' for h in roles[r]['first_fields']}|set(src.H)
    d=pd.read_csv(OUT/'donor-states.csv.gz');other.update(d.H);donor_rows=[]
    for s in SEEDS:
        states=torch.load(CACHE/'donor-states'/(str(s)+'.pt'));q=d[d.seed==s]
        for r in q.itertuples():
            z=states[r.file,r.source_k];assert state_hash(z)==r.z
            donor_rows.append(dict(seed=s,file=r.file,source_k=r.source_k,z=' '.join(format(v,'.17g') for v in z.flatten().tolist()),sha=r.z))
    pd.DataFrame(donor_rows).to_csv(OUT/'donor-values.csv.gz',index=False)
    confirm=roles['confirm']['first_fields'];assert len(set(confirm))==len(confirm)==16 and other.isdisjoint(confirm)
    old=w.read_json(fc.OUT/'registry.json')
    exclude={(r['group'],r['file']) for r in old['library']}|{(v['target']['group'],v['target']['file']) for v in old['pairs'].values()}
    assert not exclude.intersection((r['group'],r['file']) for r in reg['new'])
    raw=pd.read_csv(OUT/'analysis/issue-channel-band.csv.gz');assert len(raw)==224640
    gaps=[]
    for r in ('fit','selection')+ROLES:
        o=pd.read_csv(OUT/('oracle-'+r+'.csv.gz'));assert np.isfinite(o[['base','legal','oracle']]).all().all()
        assert (o.oracle<=o.legal+3e-12).all()
        if r in ROLES:
            g=raw[raw.cohort.str.split('_').str[0].eq(r)&raw.band.eq('all')].groupby(['cohort','file','arm','seed','k']).mse.mean()
            j=o.merge(g.rename('physical').reset_index(),validate='one_to_one')
            assert len(j)==len(o)
            # legal is a new float64 solve, not the state issued by the float32 path.
            gaps.append(j.assign(f64_minus_issued=j.legal-j.physical,
                                difference_in_map_pp=100*(j.legal-j.physical)/j.base))
            assert (j.oracle<=j.physical+2e-9*j.base+1e-12).all()
    gaps=pd.concat(gaps);gaps.to_csv(OUT/'analysis/oracle-replay.csv.gz',index=False)
    for p in (OUT/'analysis').glob('*.png'):
        if p.name!='training.png':assert Image.open(p).size==(1400,560)
    ex=w.read_json(OUT/'example/index.json')
    for tag,sha in ex['issued'].items():
        with np.load(OUT/'example'/(tag+'.npz')) as f:assert fieldhash(f['issued'])==sha
    re=pd.concat([pd.read_csv(p) for p in sorted(OUT.glob('replay-*.csv.gz'))])
    rp=re.groupby(['cohort','arm','file'])[['archived_mse','reissued_mse','map_mse']].mean().groupby(['cohort','arm']).mean()
    rp['replay_gain_difference_pp']=100*(rp.archived_mse-rp.reissued_mse)/rp.map_mse
    rp.to_csv(OUT/'analysis/replay-summary.csv')
    assert len(re)==56*3*4*2
    static=56*3*4*6;assert sum(v['prior_exact'] for v in roles.values())==static+int(re.exact.sum())
    cache=pd.read_csv(OUT/'cache-index.csv.gz');assert cache.path.nunique()==len(cache)
    for p in cache.itertuples():assert (CACHE/p.path).stat().st_size==p.bytes
    report=dict(counts=counts,primary=sum(v['verified'] for v in roles.values()),optimization=sum(v['verified'] for v in opt.values()),
                prior_fixed_exact=static,prior_adaptive_exact=int(re.exact.sum()),prior_adaptive_total=len(re),
                max_adam_single_discrepancy=max(v['adam_equivalence_max'] for v in opt.values()),cache_bytes=int(cache.bytes.sum()),
                oracle_replay_max_difference_map_pp=float(gaps.difference_in_map_pp.abs().max()),
                unique_confirmation_histories=len(confirm),distinct_from_upstream_and_used_donors=True,donor_states=len(donor_rows),
                max_previous_gain_difference_pp=float(rp.replay_gain_difference_pp.abs().max()),
                previous_max_rms=re.groupby('arm').rms.max().to_dict(),checked_leads=[1,'rotating',200])
    w.save_json(OUT/'audit.json',report);print(report,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='archive':archive()
    else:audit()
