"""Learn the first block's signed, temporally mean-free residual on source airfoil records."""
import argparse
import math
import time

import pandas as pd
import torch

from .data import ROOT, Episodes, groups
from .lag_filter import FieldPath
from .local_covariance import Tiles
from .metrics import record
from wake_audit.evaluate import configure

MODES = ('ordered', 'unordered')


def asset(mode, seed=42):
    suffix = '' if seed==42 else f'_{seed}'
    return ROOT/'weights'/f'first_ac_dipred_{mode}{suffix}.pt'


class ShortResponse:
    def __init__(self):
        self.tiles = Tiles()
        t = torch.arange(20, device='cuda') + .5
        k = torch.arange(1, 8, device='cuda')
        self.temporal = math.sqrt(2) * torch.cos(math.pi*k[:, None]*t/20)
        selections = [(self.tiles.group==i).nonzero().flatten() for i in range(80)]
        count = max(map(len, selections))
        index = torch.zeros(80, count, dtype=torch.long, device='cuda')
        mask = torch.zeros(80, count, device='cuda')
        for i, kept in enumerate(selections):
            index[i, :len(kept)] = kept
            mask[i, :len(kept)] = 1
        self.index = index
        self.mask = mask

    def harmonics(self, a, n):
        return torch.einsum('bctyx,nt->bcnyx', a-a.mean(2,keepdim=True), self.temporal[:n])/20

    def encode(self, a):
        return self.tiles.spectrum(a).flatten(1, 2).transpose(1, 2)

    def features(self, x, center, mode):
        if mode == 'unordered':
            x = x.sort(2).values
            center = center.sort(2).values
        # The last observed difference at each scale retains its temporal sign.
        differences = [x[:,:,-n:].mean(2)-x[:,:,-2*n:-n].mean(2) for n in (1,2,4,8)]
        f = torch.cat((torch.stack(differences,2), self.harmonics(center,4)),dim=2)
        return self.encode(f)

    def pack(self, f):
        z = f[:, self.index] * self.mask[None, :, :, None]
        return z.transpose(0, 1).reshape(80, -1, f.size(-1))

    def adjustment(self, x, center, match, weights, mode):
        scale = x.square().mean((1,2,3,4), keepdim=True).sqrt().clamp_min(1.e-8)
        f = self.features(x/scale, center/scale, mode)
        ids, alpha = match[:2]
        coeff = (weights[ids] * alpha[:, :, None, None, None]).sum(1)
        z = torch.einsum('bfk,bfkl->bfl', f, coeff[:, self.tiles.group])
        z = z.transpose(1,2).reshape(len(x), 2, 7, -1)
        image = self.tiles.field(z)
        delta = torch.einsum('bcnyx,nt->bctyx', image, self.temporal) * scale
        return delta-delta.mean(2, keepdim=True)


@torch.inference_mode()
def fit(seed=42):
    begin = time.perf_counter()
    ds = Episodes('dipred','fit')
    base = FieldPath('dipred')
    response = ShortResponse()
    xx = {m: [] for m in MODES}
    xy = {m: [] for m in MODES}
    n = 40
    for row in ds.rows:
        length = ds.arrays[row['file']].shape[1]
        rng = torch.Generator().manual_seed(seed + sum(map(ord,row['file'])))
        edges = torch.linspace(0,length-39,n+1).long()
        starts = [int(torch.randint(int(a),max(int(b),int(a)+1),(1,),generator=rng)) for a,b in zip(edges,edges[1:])]
        for m in MODES:
            xx[m].append(torch.zeros(80,16,16, device='cuda', dtype=torch.complex64))
            xy[m].append(torch.zeros(80,16,14, device='cuda', dtype=torch.complex64))
        for batch in groups([dict(row,start=s) for s in starts], 8):
            a = ds.load(batch,20)
            x = a[:,:,:20].contiguous()
            scale = x.square().mean((1,2,3,4), keepdim=True).sqrt().clamp_min(1.e-8)
            ref = base.system.bg.templates.context(x,[row['group']]*len(x))[3]
            b,center = base.centers(x,x,ref,0)
            y = response.pack(response.encode(response.harmonics((a[:,:,20:]-center)/scale,7)))
            for m in MODES:
                f = response.pack(response.features(x/scale, center/scale, m))
                adjoint = f.conj().transpose(1,2)
                xx[m][-1] += adjoint @ f
                xy[m][-1] += adjoint @ y
    for m in MODES:
        cov = torch.stack(xx[m]);cross = torch.stack(xy[m])
        cov = cov + .25*cov.mean(0)
        cross = cross + .25*cross.mean(0)
        power = cov.diagonal(dim1=-2,dim2=-1).real
        ridge = .12*power + .015*power.mean(-1,keepdim=True) + 1.e-6
        w = torch.linalg.solve(cov+torch.diag_embed(ridge),cross)
        torch.save(dict(w=w.cpu(), source_files=[r['file'] for r in ds.rows], seed=seed,
                        starts_per_file=n,seconds=time.perf_counter()-begin),asset(m,seed))
    print('short source residuals',len(ds.rows),n,round(time.perf_counter()-begin,1),flush=True)


@torch.inference_mode()
def screen():
    ds = Episodes('dipred','dev')
    base = FieldPath('dipred')
    response = ShortResponse()
    weights = {m:torch.load(asset(m),map_location='cuda')['w'] for m in MODES}
    rows = []
    for batch in groups(ds.cases(400,'dev'),4):
        a = ds.load(batch,20)
        x = a[:,:,:20].contiguous()
        match = base.system.bg.templates.context(x)
        b,p = base.centers(x,x,match[3],0)
        delta = response.adjustment(x,p,match,weights['ordered'],'ordered')
        other = response.adjustment(x,p,match,weights['unordered'],'unordered')
        fluct = p-p.mean(2,keepdim=True)
        axes = (2,3,4)
        orth = delta-fluct*((fluct*delta).sum(axes,keepdim=True)/fluct.square().sum(axes,keepdim=True).clamp_min(1.e-14))
        for m,v in [('flat',p),('ordered',p+delta),('unordered',p+other),('reverse',p+delta.flip(2)),
                    ('equal_plus',p+orth),('equal_minus',p-orth)]:
            record(rows,'dipred',42,'dev',m,batch,0,v,a[:,:,20:])
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/'results/short_response_dev.csv.gz',index=False)
    print(df.groupby(['condition','file','arm']).mse.mean().groupby(level=['condition','arm']).mean().unstack().to_string(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['fit','screen'])
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    configure('cuda')
    if a.task=='fit':
        fit(a.seed)
    else:
        screen()
