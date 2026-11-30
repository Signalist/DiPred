"""Check the full definition of the registered experiment, and independently replay an Arrow trajectory."""
import json
import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from .data import OUT,WEIGHTS,ROOT,dataset,digest,save,path
from .seal import verify,PERIODS
from .evaluate import Forecast,COMMON,METRICS,PLANE_METRICS
from long_piv.io_data import REAL,role_ids,index_ids
from long_piv.portable import verified as old_seal
from long_piv.equal_energy import self_test

def original_fields(r):
    with pa.memory_map(str(REAL/r['domain']/'hf_dataset'/'real'/r['shard'])) as src:
        stream=pa.ipc.open_stream(src,options=pa.ipc.IpcReadOptions(included_fields=[0,1,2]))
        for _ in range(r['batch']+1):batch=stream.read_next_batch()
        ix=r['row'];assert batch['sim_id'][ix].as_py()==r['file']
        n,h,w=r['shape'];s=r['start'];l=r['horizon']+20
        out=[]
        for k in ('u','v'):
            v=np.frombuffer(batch[k][ix].as_buffer(),dtype='<f4').reshape(n,h,w)[s:s+l]
            out.append(v.reshape(l,32,h//32,64,w//64).mean((2,4),dtype=np.float64))
        return np.stack(out).astype('f4')

def replay(cfg,role,model):
    r=dataset(role)[0];raw=original_fields(r)
    px=np.load(path(r,'x'));py=np.load(path(r,'y'))
    relative=max(abs(raw[:,:20]-px).max(),abs(raw[:,20:]-py).max())/max(1e-8,abs(raw).max())
    assert relative<1e-6
    x=torch.from_numpy(raw[None,:,:20]).cuda();arms=['native',cfg['selected']]
    preds,_,_=Forecast(model,42,arms,cfg['selected']).rollout(x,1200)
    arch=np.load(OUT/f'scores_{role}_{model}_42.npz')
    diffs={}
    for a in arms:
        field=torch.cat(preds[a],2).numpy()[0].astype('f8')
        score=((field-raw[:,20:])**2).mean((0,2,3))
        ref=arch['frames'][0,arch['arms'].tolist().index(a)]
        diff=float(np.max(np.abs(score-ref))/max(ref.max(),1e-15))
        assert diff<.003,(a,diff)
        diffs[a]=diff
    return dict(raw_normalized_delta=float(relative),max_frame_delta_over_peak_mse=diffs,frame_scores=len(arms)*1200)

def main():
    cfg=verify();old=old_seal()
    assert set(role_ids('cylinder','train'))=={r['file'] for k in ('fit','dev') for r in dataset(k)}
    assert set(r['file'] for r in dataset('fit')).isdisjoint(r['file'] for r in dataset('dev'))
    assert len({r['re'] for r in dataset('new_cylinder')})==26
    frame_count=window_count=run_count=0;summary={};max_moment=0.
    for dom,models in cfg['family'].items():
        rows=dataset(dom);name=rows[0]['domain'];prior=old['cohorts'].get(name,[])
        assert not ({r['file'] for r in rows}&{r['file'] for r in prior})
        if name=='cylinder':assert not ({r['file'] for r in rows}&set(role_ids('cylinder','train')))
        if name in ('foil','controlled_cylinder'):assert not ({r['re'] for r in rows}&{r['re'] for r in prior})
        meta=json.loads((OUT/f'data_{dom}.json').read_text());assert len(meta)==len(rows)
        for r,m in zip(rows,meta):
            assert r['file']==m['file'] and r['start']==m['start']
            assert digest(path(r,'x'))==m['x'] and digest(path(r,'y'))==m['y']
            assert r['start']+r['horizon']+20<=r['shape'][0]
        summary[dom]=dict(files=len({r['file'] for r in rows}),regimes=len({r['re'] for r in rows}),starts=len(rows),models=models)
        for model in models:
            for seed in cfg['seeds']:
                v=np.load(OUT/f'scores_{dom}_{model}_{seed}.npz')
                assert v['metrics'].tolist()==list(METRICS+PLANE_METRICS)
                assert v['arms'].tolist()==cfg['arms'][model]+list(COMMON)
                assert list(zip(v['files'],v['start']))==[(r['file'],r['start']) for r in rows]
                a,b=v['frames'],v['windows'];assert a.shape==(len(rows),len(v['arms']),1200)
                assert b.shape==(*a.shape[:2],60,16) and np.isfinite(a).all() and np.isfinite(b).all()
                denom=np.maximum(b[:,:,:,0],1e-12)
                def scaled(x):return float((abs(x)/denom).max())
                errs=[scaled(a.reshape(*a.shape[:2],60,20).mean(3)-b[:,:,:,0]),
                      scaled(b[:,:,:,0]-b[:,:,:,1]-b[:,:,:,2]),scaled(b[:,:,:,0]-b[:,:,:,11]-b[:,:,:,12]),
                      scaled(b[:,:,:,11]-b[:,:,:,13]-b[:,:,:,14])]
                assert max(errs)<1e-3,(dom,model,seed,errs);max_moment=max(max_moment,max(errs))
                assert v['numeric'].shape==(len(rows),60,4) and np.isfinite(v['numeric']).all()
                assert v['gains'].shape==(len(rows),60,6) and np.isfinite(v['gains']).all()
                assert (v['numeric'][:,:,3]>=0).all() and (v['numeric'][:,:,3]<=2).all()
                assert (v['numeric'][:,:,:3]<1e-10).all()
                frame_count+=a.size;window_count+=b[:,:,:,0].size;run_count+=1
    paired=pd.read_csv(OUT/'comparisons.csv.gz')
    verifies={}
    for span in ('mean200','tail200'):
        lo,hi=PERIODS[span];vals=[]
        for s in cfg['seeds']:
            raw=np.load(OUT/f'scores_new_cylinder_fno_{s}.npz');arms=raw['arms'].tolist()
            vals.append(raw['frames'][:,:,(20*lo):(20*hi)].mean(2))
        v=np.mean(vals,0).reshape(26,2,-1).mean(1)
        p=paired[(paired.domain=='new_cylinder')&(paired.model=='fno')&(paired.span==span)&(paired.scope=='average')&
                 (paired.arm==cfg['selected'])&(paired.reference=='native')].iloc[0]
        cross=100*(1-v[:,arms.index(cfg['selected'])].mean()/v[:,arms.index('native')].mean())
        assert abs(cross-p.effect)<2e-4
        verifies[span]=float(cross)
    self_test()
    repeated={r:replay(cfg,r,'fno') for r in ('new_cylinder','new_foil')}
    save(OUT/'audit.json',dict(runs=run_count,frame_rows=frame_count,window_rows=window_count,cohorts=summary,
                               max_relative_decomposition_residual=max_moment,primary_from_frames=verifies,independent_replay=repeated))
    print('verified',run_count,frame_count,window_count,verifies,flush=True)
if __name__=='__main__':main()
