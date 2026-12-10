"""Export real representative forecasts, common inputs, physical spectra and latent arrays."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from research.residual_20to20.data import digest
from research.residual_20to20.models import pack
from research.structured_residual.core import SOURCE_PROTOCOL
from .evaluate import STATE, METRICS, initialize, moments, predict, read_source
from .losses import ARMS
from .train import publish_json


def spectrum(matrix):
    u,s,vh = np.linalg.svd(matrix.astype(np.float64),full_matrices=False)
    power = s*s
    p = power/np.maximum(power.sum(-1,keepdims=True),1e-30)
    erank=np.exp(-(p*np.log(np.maximum(p,1e-30))).sum(-1))
    erank=np.where(power.sum(-1)>0,erank,0.)
    basis=u[:,:,:4]
    internal=basis[:-1].transpose(0,2,1) @ basis[1:]
    cs=np.linalg.svd(internal,compute_uv=False).clip(0.,1.)
    angle=np.rad2deg(np.arccos(cs))
    dist=np.sqrt(np.mean(1-cs**2,axis=-1))
    return {'sigma':s,'cum_energy':p.cumsum(-1),'effective_rank':erank,
            'left5':u[:,:,:5], 'right5':vh[:,:5], 'principal_angles_deg':angle,'subspace_dist':dist}


def spectral_fields(fields):
    arrays={}
    for name, value in fields.items():
        if name.startswith('latent'):
            matrix=value.reshape(20,32,-1)
        else:
            matrix=pack(torch.from_numpy(value.transpose(1,0,2,3))).numpy().reshape(20,32,-1)
        for key,result in spectrum(matrix).items():
            arrays[f'{name}__{key}']=result.astype(np.float32)
    return arrays


def dump(out, relative, arrays, records, context):
    target=out/relative
    target.parent.mkdir(parents=True,exist_ok=True)
    clean={k:np.ascontiguousarray(x) for k,x in arrays.items()}
    np.savez_compressed(target,**clean)
    if target.stat().st_size>=100*(1<<20):
        raise ValueError(f'Git file limit: {target}')
    records.append({'path':str(relative),'sha256':digest(target),'bytes':target.stat().st_size,
                    'arrays':{name:{'shape':list(x.shape),'dtype':str(x.dtype)} for name,x in clean.items()},**context})
    return str(relative)


def choose_methods(run):
    plan=json.loads((run/'selected.json').read_text())
    frozen=json.loads((run/'freeze.json').read_text())
    items={}
    for name,data in frozen['trained'].items():
        receipt=json.loads((run/'receipts'/f'{name}.json').read_text())
        method=data['method']
        items.setdefault(method,[]).append(receipt['validation_mse'])
    choices={'Native':['native'],'SimpleRes':['legacy'],'SimpleRes-cal':['legacy-cal'],
             'B.rho.0':['matched'],'P2-time.rho.0.03':['ordinary_smoothness']}
    for pos in range(1,6):
        keys=[k for k,v in items.items() if k.split('.')[0] in ARMS and k.startswith(f'P{pos}-') and len(v)==3 and '.rho.' in k]
        if keys:
            chosen=min(keys,key=lambda k:(np.mean(items[k]),k))
            choices.setdefault(chosen,[]).append(f'best_full_validation_P{pos}')
    negative=plan['full_negative_control']
    if negative:
        key='.'.join(negative.split('.')[2:])
        if key in items:
            choices.setdefault(key,[]).append('planned_high_weight_failure')
    conflict=plan['projection_candidate']
    if conflict:
        key='.'.join(conflict.split('.')[2:])
        choices.setdefault(key,[]).append('conflict_original')
        choices.setdefault(key.replace('.rho.','.projected.'),[]).append('conflict_projected')
    return choices


def choose_cases(records,eval_dir):
    selection=[]
    for group_idx,group in enumerate(sorted({int(row['group']) for row in records})):
        candidates=[]
        for row in records:
            if int(row['group'])!=group:
                continue
            stem=Path(row['file']).stem
            with np.load(eval_dir/'per_origin'/f'{stem}.npz') as z:
                reference=z['Native@0'][...,0].mean((1,2),dtype=np.float64)
                matched=np.stack([z[f'B.rho.0@{seed}'][...,0].mean((1,2),dtype=np.float64)
                                  for seed in (7,42,109)]).mean(0)
                effect=100*(1-matched.mean()/reference.mean())
                median_origin=int(np.argsort(reference,kind='stable')[len(reference)//2])
                candidates.append((effect,row['file'],row,median_origin))
        candidates.sort(key=lambda item:(item[0],item[1]))
        which=(0,len(candidates)//2,-1)[group_idx]
        effect,_,row,start=candidates[which]
        selection.append((row,start,effect))
    return selection


@torch.no_grad()
def export(run,cache,raw,evaluation,out,seed):
    book, windows, grids = [], [], {}
    records=json.loads(SOURCE_PROTOCOL.read_text())['records']['test']
    methods=choose_methods(run)
    requested={(m,seed) for m in methods if m!='Native'}
    initialize(run,cache,4,methods=requested)
    frozen=json.loads((run/'freeze.json').read_text())
    fits={(m['method'],m['seed']):(ident,m) for ident,m in frozen['trained'].items()}
    for row,start,baseline_gain in choose_cases(records,evaluation):
        file = row['file']
        stem = Path(file).stem
        _,pred,_ = read_source(row,cache,raw)
        base = pred[start:start+1]
        with h5py.File(raw/file,'r') as dataset:
            source=np.stack([dataset[name][start:start+40] for name in ('u','v')]).astype(np.float32)
            x,y=(dataset[name][:] for name in ('x','y'))
            t=dataset['t'][start:start+40].astype(np.float32)
            known_masks={name:dataset[name][:] for name in ('geometry_mask','solid_mask','fluid_mask')
                         if name in dataset and dataset[name].shape==x.shape}
        history,gt=torch.from_numpy(source[:,None,:,::2,::2]).transpose(0,1).split(20,dim=2)
        reference=gt-base
        dt=float(np.median(np.diff(t)))
        context={'trajectory':file,'origin':start,'geometry':'original competition NACA foil wake',
                 're':row['re'],'aoa':row['aoa'],'dt':dt,'history_frame_index':list(range(start,start+20)),
                 'target_frame_index':list(range(start+20,start+40))}
        grid_hash=hashlib.sha256(x.tobytes()+y.tobytes()+b''.join(v.tobytes() for v in known_masks.values())).hexdigest()
        if grid_hash not in grids:
            grid_arrays={'x_source':x,'y_source':y,'x':x[::2,::2],'y':y[::2,::2],**known_masks}
            grids[grid_hash]=dump(out,f'fields/grids/grid-{grid_hash[:16]}.npz',grid_arrays,book,
                                  {'trajectories':[],'geometry_masks_present':list(known_masks)})
        grid=grids[grid_hash]
        next(entry for entry in book if entry['path']==grid)['trajectories'].append(file)
        observed=dict(history=history[0].numpy(),gt=gt[0].numpy(),backbone_pred=base[0].numpy(),
                      residual_gt=reference[0].numpy(),history_source=source[:,:20],gt_source=source[:,20:],
                      history_time=t[:20],target_time=t[20:],
                      measurement_valid=np.isfinite(source[:, :, ::2, ::2]).all((0,1)))
        observed.update(spectral_fields({'residual_gt':reference[0].numpy(),'gt':gt[0].numpy(),
                                         'backbone_pred':base[0].numpy()}))
        shared=dump(out,f'fields/{stem}/shared.npz',observed,book,context)
        shared_svd=shared
        window={**context,'grid':grid,'shared':shared,'shared_svd':shared_svd,'mean_matched_b_gain_pct':baseline_gain,
                'mask_status': 'physical masks unavailable from HDF5' if not known_masks else sorted(known_masks),
                'alias':{'error_before':'residual_gt'},'models':[]}
        with np.load(evaluation/'per_origin'/f'{stem}.npz') as registry:
            for method,reasons in methods.items():
                if method=='Native':
                    window['models'].append({'method':'Native','seed':0,'selection':reasons,
                                            'alias':{'pred':'backbone_pred','error_after':'residual_gt',
                                                     'corrector':'zero correction by definition'},
                                            'mse':registry['Native@0'][start,...,0].tolist()})
                    continue
                entry=STATE['models'][(method,seed)]
                delta,a,b=predict(entry,history,base,features=True)
                result=base+delta
                error=gt-result
                metrics=moments(base,gt,delta,1. if method=='SimpleRes-cal' else entry[-1])[0].numpy()
                authoritative=registry[f'{method}@{seed}'][start]
                if not np.allclose(metrics[...,0],authoritative[...,0],atol=2e-8,rtol=2e-5):
                    raise ValueError(f'Export differs from the original full assessment: {stem}/{method}')
                arrays={'corrector':delta[0].numpy(),'pred':result[0].numpy(),'error_after':error[0].numpy()}
                features={**arrays}
                if a is not None:
                    arrays.update(latent_shallow=a[0].numpy(),latent_deep=b[0].numpy())
                    features.update(latent_shallow=arrays['latent_shallow'],latent_deep=arrays['latent_deep'])
                provenance={'method':method,'seed':seed,**context}
                arrays.update(spectral_fields(features))
                field=dump(out,f'fields/{stem}/{method}.npz',arrays,book,provenance)
                svd=field
                if entry[0]=='position':
                    net=entry[1]
                    normalization={'mean':net.mean.flatten().tolist(),'scale':net.scale.flatten().tolist(),
                                   'codec_residual_rms':float(net.rms)}
                    fit_id=fits[(method,seed)][0]
                else:
                    _,mean,scale=entry[1]
                    normalization={'mean':mean.flatten().tolist(),'scale':scale.flatten().tolist(),
                                   'output_scale':entry[2]}
                    fit_id='pdf/residual_20to20/C0/'+str(seed)
                window['models'].append({'method':method,'seed':seed,'field':field,'svd':svd,'fit_id':fit_id,
                                         'selection':reasons,'normalization':normalization,
                                         'mse':authoritative[...,0].tolist()})
        windows.append(window)
    output={'schema':1,'release_roles':'historical test excerpt only','windows':windows,'npz':book,
            'selection_rule':'Within ascending nominal Re groups choose worst, median, and best per-track gain of the matched unregularized model vs Native. Then choose the median Native MSE origin of each. Methods use the same fixed origin and seed 42.',
            'units':'original physical U/V, using exact float32 model fields and original HDF5 samples',
            'shape_conventions':{'physical':'[u/v,20,y,x]','latent':'[20,32,8,16]',
                                 'source':'[u/v,20,64,128]','model':'[u/v,20,32,64]'},
            'maps':{'physical':'pixel_unshuffle of 4x4 nonoverlapping patches, [20,32,128]. Rows velocity,dy,dx in C-major order. Columns row-major patch locations. No rescaling.',
                    'latent':'learned decoder coordinates, [20,32,128], same patch-lattice locations. Values are dimensionless.',
                    'modes':'physical/latent rank-one mode k = sigma[k] * left5[:,k] outer right5[k,:]. Physical rows can be inverted with pixel_shuffle(4). Principal angles at rank 4.'},
            'backbone_normalization':json.loads((cache/'replay_audit.json').read_text())['native']}
    publish_json(out/'field_manifest.json',output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run','cache','raw','evaluation','output'):
        p.add_argument(name,type=Path)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    export(a.run,a.cache,a.raw,a.evaluation,a.output,a.seed)


if __name__=='__main__':
    main()
