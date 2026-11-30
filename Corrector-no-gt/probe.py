"""Development scores and train-only diagnostics on autonomous native trajectories."""
import json

import numpy as np
import torch
import torch.nn.functional as F

from flow import Native, RESULTS, blocks, cases, fields, records, table, zero


def energy(x):
    return x.square().flatten(1).mean(1)


def cos(a, b):
    a, b = a.flatten(1), b.flatten(1)
    return (a*b).sum(1) / (a.norm(dim=1)*b.norm(dim=1)).clamp_min(1e-14)


def probe(split, native):
    rows = cases(split, [200] if split == 'train' else [400], 400 if split == 'development' else 200)
    horizon = 400 if split == 'development' else 200
    scores, scales = [], []
    for i in range(0, len(rows), 6):
        batch = rows[i:i+6]
        initial = fields(batch, 0, 20)
        trajectory = list(blocks(native, initial, horizon, 20, zero))
        y = fields(batch, 20, horizon)
        for t, x, b, _ in trajectory:
            target = y[:,:,t:t+20]
            r = target - b
            low = F.avg_pool2d(F.pad(r.flatten(0,2)[:,None], (2,2,2,2), mode='replicate'), 5, 1).reshape_as(r)
            anchor = initial.mean(2,keepdim=True)
            for band, z in [('full',r), ('box5',low), ('detail', r-low)]:
                a = z.mean(2,keepdim=True)
                zm = z-a
                gram = z.transpose(1,2).reshape(len(z),20,-1)
                eig = torch.linalg.eigvalsh((gram @ gram.transpose(1,2)).double().cpu()).flip(1).cuda().clamp_min(0)
                s = eig.sum(1)
                values = dict(shared=energy(a)/energy(z), pca1=eig[:,0]/s, pca4=eig[:,:4].sum(1)/s,
                              adj=cos(z[:,:,1:],z[:,:,:-1]), lag10=cos(z[:,:,10:],z[:,:,:-10]),
                              centered_adj=cos(zm[:,:,1:],zm[:,:,:-1]), centered_lag10=cos(zm[:,:,10:],zm[:,:,:-10]))
                for j,row in enumerate(batch):
                    scales.append(dict(file=row['file'],t=t,band=band,**{k:float(v[j]) for k,v in values.items()}))
            z = dict(native=energy(r), initial_mean=energy(target-anchor), block_mean_only=energy(target-b.mean(2,keepdim=True)),
                     native_fluct=energy(b-b.mean(2,keepdim=True)), truth_fluct=energy(target-target.mean(2,keepdim=True)),
                     anchor_block=energy(target - (b-b.mean(2,keepdim=True)+anchor)),
                     ref_drift=energy(b.mean(2,keepdim=True)-anchor))
            for j,row in enumerate(batch):
                scores.append(dict(file=row['file'],t=t,**{k:float(v[j]) for k,v in z.items()}))
    table(RESULTS / ('probe_'+split+'.csv'), scores)
    table(RESULTS / ('relation_'+split+'.csv'), scales)
    for t in [0,20,180,horizon-20]:
        rr=[v for v in scores if v['t']==t]
        print(split,t,{k:round(np.mean([a[k] for a in rr]),8) for k in z}, flush=True)


if __name__ == '__main__':
    with torch.no_grad():
        backbone = Native()
        probe('development', backbone)
        probe('train', backbone)
