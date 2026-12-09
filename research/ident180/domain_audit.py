"""Check prospective numerical source metadata against its experimental counterpart."""
import hashlib
import pyarrow as pa
from torch.nn import functional as F
from .common import *

def geometry(path,r,name):
    with pa.memory_map(str(path)) as fd:
        rd=pa.ipc.open_stream(fd,options=pa.ipc.IpcReadOptions(included_fields=[0,7,10,13]))
        for _ in range(r['batch']+1):block=rd.read_next_batch()
        i=r['row'];assert block['sim_id'][i].as_py()==name
        xy=np.stack([np.frombuffer(block[key][i].as_buffer(),'<f8').reshape(r['dims'][1:]) for key in ('x','y')])
        t=np.frombuffer(block['t'][i].as_buffer(),'<f8')[::r['stride']]
        assert len(t)>=400 and np.allclose(np.diff(t),.02)
        return F.interpolate(torch.from_numpy(xy)[None],size=(32,64),mode='area')[0].numpy(),t.copy()

def run():
    catalog=load(ROOT/'research/window_transfer/results/panels.json')['inventory'];report=[]
    for r in rows('numerical')[::2]:
        real=next(v for v in catalog if v['domain']==r['domain'] and v['file']==r['sim_id'])
        base=ARCHIVE/r['domain']/'hf_dataset';sim=base/'numerical'/r['shard']
        s,st=geometry(sim,r,r['sim_id']);v,vt=geometry(base/'real'/real['shard'],real,r['sim_id'])
        bounds=lambda a:[[float(q.min()),float(q.max())] for q in a]
        norm=np.ptp(v.reshape(2,-1),axis=1)
        report.append(dict(file=r['file'],matched_real=real['file'],boundary_condition=r['sim_id'].split('.')[0] if r['domain']=='cylinder' else r['sim_id'][:-3],
            sim_shape=r['dims'],real_shape=real['dims'],sim_spatial_bounds=bounds(s),real_spatial_bounds=bounds(v),
            fractional_grid_rms=(np.sqrt(np.mean((s-v)**2,axis=(-1,-2)))/norm).tolist(),
            t0_sim=st[0],t0_real=vt[0],dt_sim=float(np.median(np.diff(st))),dt_real=float(np.median(np.diff(vt))),
            sim_xy_sha=sha(s.tobytes()),real_xy_sha=sha(v.tobytes())))
    raw=SOURCE.parents[1]/'OLD/REALPDE/realpdebench-competition/data/train_real'
    known=load(ROOT/'research/feedback_identification/eval_protocol/manifest.json')['files']
    backbone=load(ROOT/'results/corrector_spacetime_validation/reference_lineage.json')['backbone']['training_files']
    prior=load(ROOT/'research/residual_mechanism/results/cross22-cache.json')
    import re
    catalogued={r['name'] for r in known if r['domain']=='historical'}|set(backbone)|set(re.findall(r'\d+_\d+[.]h5',str(prior)))
    unresolved=sorted({f.name for f in raw.glob('*.h5')}-catalogued)
    old=load(ROOT/'results/corrector_spacetime_validation/period_plan.json')['independent']['documented']
    save(RESULTS/'source-audit.json',dict(numerical=report,publisher_manifest=digest(ARCHIVE/'README.md'),upstream=load(PARENT/'results/upstream.json'),
        historical_files=len(list(raw.glob('*.h5'))),remaining_historical={n:old.get(n,{}) for n in unresolved},
        current_roles={s:sorted({r['file'] for r in rows(s)}) for s in ('train','inner','dev','outer')},
        perspective='Paired CFD versus PIV; matching sampled components, condition names and array reduction. No proof of identical unobserved flow or boundary forcing. Record-level independence is relative to the audited project manifests.'))
if __name__=='__main__':run()
