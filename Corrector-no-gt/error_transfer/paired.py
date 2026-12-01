"""Fit a space-time residual response on paired autonomous histories with the same physical future."""
import argparse
import time
import torch

from .data import Episodes, ROOT, groups
from .metrics import record, save
from .model import System, phase
from .response import Bands, Stats
from wake_audit.evaluate import configure


class Response:
    def __init__(self, domain, mode, backbone_seed=42):
        self.system = System(domain, backbone_seed)
        self.bands = Bands()
        self.mode = mode
        self.fixed = None
        if domain == 'dipred' and mode != 'independent':
            from residual_evolution.position import Policy
            self.fixed = Policy('flat', 42)

    def inputs(self, x, h, r, t, scale, reverse=False):
        if self.mode == 'independent':
            # Reference and initialization alone. The readout has the same dimensions.
            b, h, p = r, x, r
        else:
            b = self.system.base(h.contiguous())
            p = self.system.center(x, h, b, r, t)
            if self.fixed is not None:
                c = p-b
                p = b+self.fixed(x,h,b,t,r[:,:,:1],c)
        order = 'reverse' if reverse else ('unordered' if self.mode == 'unordered' else 'ordered')
        f = self.bands.features(x/scale,h/scale,b/scale,r/scale,p/scale,order)
        return p, f

    def budget(self, x, r, scale):
        # Per frequency and component, estimated using the true initial block and source reference only.
        # The resulting budget cannot increase with an erroneous self-published history.
        base = x.mean(2,keepdim=True)
        def energy(a):
            return torch.fft.rfft2((a-base)/scale,norm='ortho').abs().square().mean(2)
        return 2*(energy(x)+energy(r)).clamp_min(1.e-16).sqrt().flatten(2).transpose(1,2)

    def residual(self, f, weights, limit, mode):
        z = torch.einsum('bfk,fkl->bfl', f, weights[self.bands.index])
        z = z.reshape(len(f),-1,2,5)
        if mode != 'uncapped':
            relative = limit / z.abs().square().sum(-1).clamp_min(1.e-16).sqrt()
            z = z * relative.clamp(max=1).unsqueeze(-1)
        if mode == 'half':
            z = z*.5
        return self.bands.invert(z.flatten(2))

    def rollout(self, x, reference, weights, arm):
        h = x
        scale = x.square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(1.e-7)
        for t in range(0, reference.size(2), 20):
            r = reference[:,:,t:t+20]
            p, f = self.inputs(x,h,r,t,scale,arm=='reverse')
            if weights is None:
                h = p
            else:
                d = self.residual(f,weights[phase(t)],self.budget(x,r,scale),arm)
                h = p+scale*d
            h = h.contiguous()
            yield h


def weights_file(domain, mode, seed, backbone):
    return ROOT/'weights'/f'paired_{domain}_{mode}_{seed}_b{backbone}.pt'


@torch.inference_mode()
def fit(domain, mode, seed, backbone):
    data = Episodes(domain,'fit')
    samples = data.cases(400,'fit',seed)
    model = Response(domain,mode,backbone)
    start = time.perf_counter()
    stats = Stats(model.bands)
    weights = None
    for epoch in range(3):
        for batch in groups(samples,8):
            a = data.load(batch,400)
            x = a[:,:,:20].contiguous()
            exclude = [row['group' if domain=='dipred' else 'file'] for row in batch]
            ref = model.system.reference(x,400,exclude)
            scale = x.square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(1.e-7)
            h = x
            # Alter only already released, self-generated history. Both branches share the same target.
            error_shape = x-x.mean(2,keepdim=True)
            for t in range(0,400,20):
                j = phase(t)
                r = ref[:,:,t:t+20]
                p, f = model.inputs(x,h,r,t,scale)
                y = model.bands.target((a[:,:,20+t:40+t]-p)/scale)
                stats.add(j,f,y)
                if t and mode not in ('independent','plain'):
                    # Disturb levels along a seen correction and phase along the observed initial motion.
                    # Using a cyclic shift avoids always exciting the same temporal coefficient.
                    sign = 1 if (t//20+epoch)%2 else -1
                    h2 = h+sign*(last_change+error_shape.roll(t//20+3*epoch,2))
                    p2, f2 = model.inputs(x,h2,r,t,scale)
                    dy = model.bands.target((p-p2)/scale)
                    # The physical future cancels exactly in this finite-difference target.
                    stats.add(j,f2-f,dy)
                if weights is None:
                    published = p
                else:
                    published = p+scale*model.residual(f,weights[j],model.budget(x,r,scale),'ordered')
                last_change = published-r
                h = published.contiguous()
        weights = stats.solve('complex')
        torch.cuda.synchronize()
        state = dict(weights=weights.cpu(),domain=domain,mode=mode,seed=seed,backbone=backbone,
                     epochs=epoch+1,train_origins=len(samples),seconds=time.perf_counter()-start)
        dest = weights_file(domain,mode,seed,backbone)
        if epoch in (0,2):
            torch.save(state, dest if epoch==2 else dest.with_suffix('.first.pt'))
        print('paired fit',domain,mode,epoch,round(state['seconds'],1),flush=True)


@torch.inference_mode()
def score(domain, arms, seed, backbone, role, H):
    data = Episodes(domain,role)
    cases = data.cases(H,role,seed)
    rows = []
    for arm in arms:
        mode = arm if arm in ('unordered','plain','independent') else 'ordered'
        model = Response(domain,mode,backbone)
        weights = None
        if arm != 'base':
            dest = weights_file(domain,mode,seed,backbone)
            if arm=='first':
                dest = dest.with_suffix('.first.pt')
            weights = torch.load(dest,map_location='cuda')['weights']
        for batch in groups(cases,6):
            a = data.load(batch,H)
            x = a[:,:,:20].contiguous()
            ref = model.system.reference(x,H)
            for j,v in enumerate(model.rollout(x,ref,weights,arm)):
                t = j*20
                record(rows,domain,seed,role,f'paired_b{backbone}_{arm}',batch,t,v,a[:,:,20+t:40+t])
        print('paired score',domain,arm,flush=True)
    save(rows,domain,role,H,seed)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=('fit','score'))
    p.add_argument('domain',choices=('dipred','forced'))
    p.add_argument('--arms',nargs='+',default=['ordered','unordered','plain','independent'])
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--backbone',type=int,default=42)
    p.add_argument('--role',choices=('dev','test'),default='dev')
    p.add_argument('--horizon',type=int,default=400)
    args=p.parse_args()
    configure('cuda')
    if args.task=='fit':
        for mode in args.arms:
            fit(args.domain,mode,args.seed,args.backbone)
    else:
        score(args.domain,args.arms,args.seed,args.backbone,args.role,args.horizon)
