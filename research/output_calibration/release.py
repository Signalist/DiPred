"""Package a portable physical example and verify the fresh sources, probes and release."""
import csv,re
from PIL import Image
from .probe import *
from .score import NEW
from .data import DOMAINS,ROOT,pa,F,Native


def archive():
    rows=[]
    for p in sorted(CACHE.rglob('*')):
        if p.is_file():
            assert p.suffix!='.partial'
            rows.append(dict(path=str(p.relative_to(CACHE)),bytes=p.stat().st_size,sha=w.digest(p)))
    pd.DataFrame(rows).to_csv(OUT/'cache-index.csv.gz',index=False)
    print('local files/bytes',len(rows),sum(r['bytes'] for r in rows),flush=True)


def example():
    s=42;role='final';name=files(role,s)[0];k=3;dst=OUT/'example';dst.mkdir(exist_ok=True)
    base,arch=fields(role,name,s);m=pd.read_csv(OUT/'scores'/role/str(s)/(name+'.csv.gz'))
    actual=np.memmap(CACHE/'issued'/role/str(s)/(name+'.f32'),mode='r',dtype='f4').reshape(-1,10,2,20,32,64)
    with np.load(snap(role,name,k)) as data:np.savez_compressed(dst/'conditions.npz',**dict(data))
    np.savez_compressed(dst/'reveal.npz',Y=np.load(snap(role,name,k).with_name('3-label.npy')))
    q=m[m.k==k];q.to_csv(dst/'issued.csv',index=False)
    for r in q.itertuples():
        a=(arch if r.source=='base' else actual)[r.offset];assert fieldhash(a)==r.issued
        np.savez_compressed(dst/(r.arm+'.npz'),field=a)


@torch.no_grad()
def fresh():
    registry=w.read_json(OUT/'register.json')
    prev=w.read_json(old.OUT/'registry.json');library=w.read_json(fc.OUT/'registry.json')['library']
    used={(r['group'],r['file']) for r in library}|{(r['target']['group'],r['target']['file']) for r in prev['pairs'].values()}
    chosen={(r['domain'],r['file']) for r in registry['selected']};assert len(chosen)==24 and chosen.isdisjoint(used)
    orig=pd.read_csv(w.OUT/'sources.csv.gz');others=set(orig.H)|set(pd.read_csv(old.OUT/'donor-states.csv.gz').H)
    for r in OLD:others.update(w.read_json(old.OUT/('scores-'+r+'-audit.json'))['first_fields'])
    src=w.read_json(OUT/'fresh.json');starts={q['H0'] for q in src};assert len(starts)==24 and not starts.intersection(others)
    nat=Native(device=w.DEVICE);checked=0
    for row,r in zip(src,registry['selected']):
        assert row['file']==r['domain']+'-'+r['file']
        p=CACHE/'fresh'/(row['file']+'.pt');assert w.digest(p)==row['sha'];hs,bs,ys=torch.load(p)
        with pa.memory_map(str(ROOT/r['domain']/'hf_dataset/real'/r['shard'])) as m:
            rd=pa.ipc.open_stream(m,options=pa.ipc.IpcReadOptions(included_fields=[0,1,2,13]))
            for _ in range(r['batch']+1):bb=rd.read_next_batch()
            assert bb['sim_id'][r['row']].as_py()==r['file']
            t=np.frombuffer(bb['t'][r['row']].as_buffer(),'<f8')[::r['stride']][:820];assert np.allclose(np.diff(t),.02)
            uv=np.stack([np.frombuffer(bb[c][r['row']].as_buffer(),'<f4').reshape(r['dims'])[::r['stride']][:820] for c in ('u','v')],1)
        x=F.interpolate(torch.from_numpy(uv),size=(32,64),mode='area')
        for k in range(4):
            n=k*200;assert torch.equal(x[n:n+20].transpose(0,1),hs[k])
            assert torch.equal(x[n+20:n+220],ys[k].transpose(1,2).reshape(200,2,32,64))
            pred=hs[k:k+1].to(w.DEVICE)
            for b in bs[k]:
                pred=nat(pred);assert torch.equal(pred[0].cpu(),b);checked+=1
    w.save_json(OUT/'fresh-audit.json',dict(independent_files=len(starts),original_velocity_frames=24*820,backbone_blocks_exact=checked))


def probes():
    rows=[];lock=w.read_json(OUT/'freeze.json')
    for role in TRAIN+VALID:
        for seed in SEEDS:
            for name in files(role,seed):
                p=OUT/'probes'/role/str(seed)/(name+'.csv.gz')
                m=pd.read_csv(p);raw=np.memmap(CACHE/'probes'/role/str(seed)/(name+'.f32'),mode='r',dtype='f4').reshape(-1,10,2,20,32,64)
                src=pd.read_csv(OUT/'scores'/role/str(seed)/(name+'.csv.gz'));src=src[src.arm==lock['Flin']].set_index('k')
                with np.load(p.with_name(name+'.npz')) as ar:lead=ar['lead']
                last={mode:np.zeros(4) for mode in MODES}
                for k,sub in m.groupby('k'):
                    assert set(sub['mode'])==set(MODES)
                    y=np.load(snap(role,name,k).with_name(str(k)+'-label.npy'))[0]
                    for v in sub.itertuples():
                        assert v.snapshot==src.loc[k].snapshot and v.Flin==src.loc[k].issued and v.labels_before==k*200
                        np.testing.assert_array_equal(np.fromstring(v.z_before,sep=' '),last[v.mode]);last[v.mode]=np.fromstring(v.z_after,sep=' ')
                        assert fieldhash(raw[v.offset])==v.issued
                        e=raw[v.offset].astype('f8')-y
                        mse=np.einsum('bctxy,bctxy->cbt',e,e).reshape(2,200)/2048
                        np.testing.assert_allclose(mse,lead[v.Index],atol=1e-13);np.testing.assert_allclose(mse.mean(),v.mse,atol=1e-13)
                rows.append(m.assign(role=role))
    physical=pd.concat(rows);diag=pd.read_csv(OUT/'probe-development.csv.gz')
    j=physical.merge(diag,on=['role','file','seed','k','mode','cohort'],validate='one_to_one')
    assert len(j)==len(physical)==len(diag);diff=100*(j.issued_risk-j.mse)/j.flin_mse
    val=j[j.role.isin(VALID)&j['mode'].eq('project')];risk=risks(val,{'mse_map':val.flin_mse.values},val.mse.values,'project')
    assert abs(risk['score']-lock['probe_validation']['score'])<1e-5
    w.save_json(OUT/'probe-audit.json',dict(records=len(j),max_risk_replay_pp=float(abs(diff).max()),validation=risk))


def audit():
    lock=w.read_json(OUT/'freeze.json')
    assert lock['linear_receipt']==w.digest(OUT/'linear-freeze.json') and lock['register']==w.digest(OUT/'register.json')
    assert lock['protocol']==w.digest(HERE/'protocol.json') and lock['parent']==w.digest(old.OUT/'freeze.json')
    m,_=read(TRAIN);idx=m[(m.seed==42)&(m.k>0)];assert len(idx)==191 and idx.file.nunique()==65
    for seed in SEEDS:
        rec=w.read_json(OUT/('prior-'+str(seed)+'.json'));assert rec['backwards']==100 and rec['episode_exposures']==19100
        assert rec['selected']==np.argmin([v['score'] for v in rec['curve']]) and rec['gradient_last']>0
        assert np.array_equal(rec['curve'][rec['selected']]['precision'],lock['learned'][str(seed)])
    counts={};total=0;verified=0;max_field=0.;max_pp=0.
    for r in ('fit',)+ROLES:
        q=w.read_json(OUT/('audit-'+r+'.json'));counts[r]=q['records'];total+=q['records'];verified+=q['channel_leads']
        max_field=max(max_field,q['max_old_vs_transported_field']);max_pp=max(max_pp,q['max_old_vs_transported_map_pp'])
    assert total==23688 and verified==400*total
    for path in (OUT/'analysis').glob('*.png'):
        if path.name!='training.png':assert Image.open(path).size==(1400,560)
    images=list((OUT/'analysis').glob('*-gain.png'));assert len(images)==12
    d=pd.read_csv(OUT/'analysis/gain-transfers.csv.gz');assert len(d)==6768
    fresh=w.read_json(OUT/'fresh-audit.json');assert fresh['backbone_blocks_exact']==960
    probes=w.read_json(OUT/'probe-audit.json');assert not lock['probe']
    cache=pd.read_csv(OUT/'cache-index.csv.gz');assert cache.path.nunique()==len(cache)
    for p in cache.itertuples():assert (CACHE/p.path).stat().st_size==p.bytes
    ex=pd.read_csv(OUT/'example/issued.csv')
    for row in ex.itertuples():
        with np.load(OUT/'example'/(row.arm+'.npz')) as ar:assert fieldhash(ar['field'])==row.issued
    w.save_json(OUT/'audit.json',dict(records=counts,total=total,physical_channel_leads=verified,local_files=len(cache),
                local_bytes=int(cache.bytes.sum()),affine_channel_records=len(d),old_vs_transported_max_field=max_field,
                old_vs_transported_max_map_pp=max_pp,development_probe_issues=probes['records'],fresh_files=fresh['independent_files']))
    print(total,'main forecasts',probes['records'],'development diagnostics',flush=True)


def ledger(action):
    path=OUT/'artifacts.csv';rows=[['path','bytes','sha256']]
    for p in sorted(HERE.rglob('*')):
        if p.is_file() and p!=path and p.suffix!='.pyc':rows.append([str(p.relative_to(HERE)),str(p.stat().st_size),w.digest(p)])
    if action=='ledger':
        with path.open('w') as f:csv.writer(f,lineterminator='\n').writerows(rows)
    else:
        with path.open() as f:assert list(csv.reader(f))==rows
    print(len(rows)-1,'published artifacts',flush=True)


if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd in ('check','ledger'):ledger(cmd)
    elif cmd=='fresh':w.setup();fresh()
    elif cmd=='probes':probes()
    elif cmd=='archive':archive()
    elif cmd=='example':example()
    elif cmd=='audit':audit()
    else:raise ValueError(cmd)
