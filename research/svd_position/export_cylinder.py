"""Append a controlled-cylinder example with hash-verified original Arrow samples."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from research.residual_20to20.data import digest, predict_native
from research.structured_residual.core import Native
from .evaluate import STATE, initialize, predict
from .export import choose_methods, dump, spectral_fields
from .train import publish_json
from .transfer import CYLINDER

LEDGER=Path('Corrector-no-gt/wake_audit/results/record_history.csv')


def source_slice(part,case,start):
    import pyarrow as pa
    with pa.memory_map(str(part)) as source:
        reader=pa.ipc.open_stream(source)
        for _ in range(case['batch']+1):
            batch=reader.read_next_batch()
        j=case['row']
        if batch['sim_id'][j].as_py()!=case['file']:
            raise ValueError('Invalid cylinder Arrow record identity')
        shape=tuple(case['shape'])
        fields=np.stack([np.frombuffer(batch[name][j].as_buffer(),'<f4').reshape(shape)[start:start+40]
                         for name in ('u','v')])
        grids={name:np.frombuffer(batch[name][j].as_buffer(),'<f8').reshape(
            batch[f'{name}_shape_h'][j].as_py(),batch[f'{name}_shape_w'][j].as_py()).copy()
               for name in ('x','y')}
        time=np.frombuffer(batch['t'][j].as_buffer(),'<f8')[start:start+40].copy()
    if fields.shape!=(2,40,64,128) or not np.isfinite(fields).all():
        raise ValueError('Incomplete source cylinder excerpt')
    return fields,grids,time


def source_identity(arrow_root):
    case=min(json.loads(CYLINDER.read_text()),key=lambda r:(r['re'],r['file']))
    with LEDGER.open() as stream:
        row,=[r for r in csv.DictReader(stream) if r['domain']=='controlled_cylinder' and
              r['kind']=='real' and r['file']==case['file']]
    part=arrow_root/case['shard']
    if digest(part)!=row['object_sha256']:
        raise ValueError('Public Arrow version does not match the historical source ledger')
    return case,row,part


@torch.no_grad()
def export(args):
    out=args.output
    context_path=out/'field_manifest.json'
    packet=json.loads(context_path.read_text())
    case,row,part=source_identity(args.arrow)
    start=0
    source,grids,time=source_slice(part,case,start)
    if any(w['trajectory']==case['file'] for w in packet['windows']):
        raise ValueError('Controlled cylinder example is already indexed')
    path=args.pooled/'controlled_cylinder/real'/(Path(case['file']).stem+'.npy')
    if digest(path)!=case['sha256']:
        raise ValueError('Changed model-grid cylinder archive')
    x_np=np.load(path,mmap_mode='r')[:,start:start+40].copy()
    rebuilt=F.avg_pool2d(torch.from_numpy(source),(2,2)).numpy()
    np.testing.assert_allclose(rebuilt,x_np,atol=2e-8,rtol=2e-6)
    h,y=torch.from_numpy(x_np[None]).cuda().split(20,dim=2)
    native=Native()
    base=predict_native(native,h)
    residual=y-base
    method_set=choose_methods(args.run)
    initialize(args.run,args.cache,4,'cuda',methods={(m,42) for m in method_set if m!='Native'})
    full_test=pd.read_csv(out/'controlled_cylinder_scores.csv.gz')
    lookup=json.loads((args.run/'freeze.json').read_text())
    fit_ids={(v['method'],v['seed']):k for k,v in lookup['trained'].items()}
    context={'trajectory':case['file'],'origin':start,'geometry':'RealPDEBench measured controlled cylinder',
             're':case['re'],'aoa':None,'dt':float(np.median(np.diff(time))),
             'history_frame_index':list(range(start,start+20)),'target_frame_index':list(range(start+20,start+40)),
             'source_kind':'arrow','arrow_sha256':row['object_sha256'],'arrow_file':case['shard'],
             'source_batch':case['batch'],'source_row':case['row'],'source_shape':case['shape'],
             'model_preprocessing':'previously issued 2x2 area pooling, with exact archived physical model input'}
    book=packet['npz']
    tag='fields/controlled_cylinder/'+Path(case['file']).stem
    grid={k+'_source':v for k,v in grids.items()}
    for key,v in grids.items():
        grid[key]=v.reshape(32,2,64,2).mean((1,3))
    grid_file=dump(out,tag+'/grid.npz',grid,book,context)
    shared=dict(history=h[0].cpu().numpy(),gt=y[0].cpu().numpy(),backbone_pred=base[0].cpu().numpy(),
                residual_gt=residual[0].cpu().numpy(),history_source=source[:,:20],gt_source=source[:,20:],
                history_time=time[:20],target_time=time[20:],
                measurement_valid=np.isfinite(x_np).all((0,1)))
    shared.update(spectral_fields({k:shared[k] for k in ('gt','backbone_pred','residual_gt')}))
    shared_file=dump(out,tag+'/shared.npz',shared,book,context)
    window={**context,'grid':grid_file,'shared':shared_file,'shared_svd':shared_file,
            'mask_status':'physical masks unavailable from Arrow schema','alias':{'error_before':'residual_gt'},
            'models':[],'selection_rule':'Lowest registered Reynolds condition, filename order, origin zero. No model performance used.'}
    for method,reasons in method_set.items():
        key=(method,42)
        if method=='Native':
            delta=torch.zeros_like(y); a=b=None
            normalization={}
            fit_id='pdf/frozen_backbone'
            seed=0
        else:
            model=STATE['models'][key]
            delta,a,b=predict(model,h,base,features=True)
            if model[0]=='legacy':
                _,mean,scale=model[1]
                normalization={'mean':mean.flatten().tolist(),'scale':scale.flatten().tolist(),'output_scale':model[2]}
                fit_id='pdf/residual_20to20/C0/42'
            else:
                net=model[1]
                normalization={'mean':net.mean.flatten().tolist(),'scale':net.scale.flatten().tolist(),
                               'codec_residual_rms':float(net.rms)}
                fit_id=fit_ids[key]
            seed=42
        pred=base+delta
        after=y-pred
        mse=after.square().mean((-2,-1))[0].cpu().numpy()
        previous=full_test[(full_test.trajectory==case['file'])&(full_test.method==method)&
                           (full_test.seed==seed)&(full_test.origin==start)]
        if len(previous):
            scores=previous.pivot(index='channel',columns='lead',values='mse').loc[['u','v']].to_numpy()
            np.testing.assert_allclose(mse,scores,atol=2e-7,rtol=2e-5)
            reference='cross_geometry_window_scores'
        else:
            reference='supplemental_same_window_replay'
        entry={'method':method,'seed':seed,'fit_id':fit_id,'normalization':normalization,'selection':reasons,
               'mse':mse.tolist(),'score_origin':reference}
        if method=='Native':
            entry['alias']={'pred':'backbone_pred','error_after':'residual_gt','corrector':'zero correction by definition'}
        else:
            arrays={'corrector':delta[0].cpu().numpy(),'pred':pred[0].cpu().numpy(),'error_after':after[0].cpu().numpy()}
            if a is not None:
                arrays['latent_shallow']=a[0].cpu().numpy()
                arrays['latent_deep']=b[0].cpu().numpy()
            arrays.update(spectral_fields(arrays))
            target=dump(out,tag+'/'+method+'.npz',arrays,book,{**context,'method':method,'seed':seed})
            entry.update(field=target,svd=target)
        window['models'].append(entry)
    packet['windows'].append(window)
    packet['release_roles']='historical Foil test excerpts and a separate frozen controlled-cylinder geometry excerpt'
    publish_json(context_path,packet)
    print(case['file'],len(method_set),'Arrow and actual model forecasts verified',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run','cache','arrow','pooled','output'):
        p.add_argument(name,type=Path)
    export(p.parse_args())


if __name__=='__main__':
    main()
