"""Calibrate a prefix posterior against current autonomous DiPred forecasts."""
import argparse
import os
import tempfile
import time

import pandas as pd
import torch

from .compare_paths import cases as evaluation_cases
from .components import components
from .data import Episodes, ROOT, groups
from long_piv import backbone as fourier, correction as historical
from .lag_filter import FieldPath
from spatial_subspace.common import Background
from residual_evolution.position import Policy
from residual_evolution.intervention import Intervention
from .metrics import record
from .model import phase
from .trajectory_gain import Gain, Library, wpath
from .prefix_posterior import Posterior, inputs
from .short_response import ShortResponse, asset as pulse_file
from wake_audit.evaluate import configure


def checkpoint(mode, seed):
    return ROOT/'weights'/f'posterior_dipred_{mode}_{seed}.pt'


def spatial_basis():
    nodes = torch.eye(8, device='cuda').reshape(1, 8, 2, 4)
    return torch.nn.functional.interpolate(nodes, size=(32, 64), mode='bilinear', align_corners=True)[0]


class RegionalMoments:
    def __init__(self, n, basis):
        self.basis = basis.flatten(1)
        self.products = (self.basis[:, None] * self.basis[None, :]).flatten(0, 1)
        self.gram = torch.zeros(n, 4, 2, 3, 8, 3, 8, dtype=torch.float64, device='cuda')
        self.rhs = torch.zeros(n, 4, 2, 3, 8, dtype=torch.float64, device='cuda')
        # Neighbor regularization is shared by every mechanism and baseline.
        y, x = torch.meshgrid(torch.arange(2, device='cuda'), torch.arange(4, device='cuda'), indexing='ij')
        loc = torch.stack((y.flatten(), x.flatten()), 1)
        adj = ((loc[:,None]-loc[None]).abs().sum(-1) == 1).float()
        self.laplacian = torch.diag(adj.sum(1)) - adj

    def add(self, i, j, features, error, weight):
        for k, f in enumerate(features):
            prod = (f * error * weight).sum((0, 2)).flatten(1)
            self.rhs[i, j, :, k] += prod @ self.basis.T
            for l in range(k + 1):
                term = f * features[l] * weight
                grid = term.sum((0, 2)).flatten(1) * (error.size(2) // term.size(2))
                gram = (grid @ self.products.T).reshape(2, 8, 8)
                self.gram[i, j, :, k, :, l, :] += gram
                if k != l:
                    self.gram[i, j, :, l, :, k, :] += gram.transpose(1, 2)

    def solve(self):
        matrix = self.gram.clone()
        for k in range(3):
            block = matrix[..., k, :, k, :]
            power = block.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True)
            block += .16 * power.unsqueeze(-1) * self.laplacian
        matrix = matrix.flatten(-4, -3).flatten(-2)
        diag = matrix.diagonal(dim1=-2, dim2=-1)
        matrix += torch.diag_embed(.06 * diag + .003 * diag.mean(-1, keepdim=True) + 1.e-8)
        gains = torch.linalg.solve(matrix, self.rhs.flatten(-2).unsqueeze(-1)).squeeze(-1)
        return gains.reshape_as(self.rhs).float().clamp(-1.25, 1.25)


class Airfoil:
    def __init__(self, base, sources, mode, seed=42):
        self.base = base
        self.action, delimiter, mechanism = mode.partition('__')
        if not delimiter:
            self.action, mechanism = 'feedback', mode
        self.wave = mechanism.startswith('wave_')
        mode = mechanism[len('wave_'):] if self.wave else mechanism
        if self.wave:
            self.short = ShortResponse()
            self.short_mode = 'unordered' if 'exchangeable' in mode or mode.endswith('simple') else 'ordered'
            self.short_weights = torch.load(pulse_file(self.short_mode,seed),map_location='cuda')['w']
        self.regional = mode.startswith('region_')
        self.mode = mode[len('region_'):] if self.regional else mode
        if self.regional:
            self.spatial = spatial_basis()
        tiles, bank = sources
        covariance = self.mode if self.mode in ('exchangeable','transport','estimated_noise','coherent','coherent_exchangeable','coherent_plain','coherent_amplitude','coherent_fixed','coherent_fixed_exchangeable') else 'ordered'
        self.state = Posterior(covariance, tiles, bank['cov'])

    def initialize(self, x, match, horizon):
        self.x = self.h = x
        self.ref = match[3]
        self.donors = match[:2]
        if self.mode == 'simple':
            prefix = x.mean(2, keepdim=True)
            self.background = prefix if self.regional else (self.ref + prefix) / 2
        else:
            history = x.flip(2) if self.action == 'reverse' else x
            self.state.initialize(history, match, horizon)
            self.background = self.state.background
        return self

    def step(self, t, b, gains, center=None):
        if center is None:
            p = self.base.system.center(self.x, self.h, b, self.ref, t)
            center = b + self.base.flat(self.x, self.h, b, t, self.ref, p-b)
        mean = center.mean(2, keepdim=True)
        transient = 0 if self.action == 'static' or self.mode in ('simple', 'static') else self.state.transient(t, 20)
        fields = self.background-mean, transient-(center-mean)
        g = gains[phase(t)]
        if self.regional:
            fields = self.ref-mean, self.background-self.ref, fields[1]
            weights = torch.einsum('cfk,kyx->cfyx', g, self.spatial)
            v = center + sum(weights[:, i][None, :, None] * f for i, f in enumerate(fields))
        else:
            v = center + sum(g[:, i].reshape(1, 2, 1, 1, 1) * f for i, f in enumerate(fields))
        self.applied_pulse = None
        if t == 0 and self.wave and self.action != 'drop':
            correction = self.short.adjustment(self.x, center, self.donors, self.short_weights, self.short_mode)
            fluct = v - v.mean(2, keepdim=True)
            axes = (2,3,4)
            norm = fluct.square().sum(axes,keepdim=True).clamp_min(1.e-16)
            orthogonal = correction - fluct*((correction*fluct).sum(axes,keepdim=True)/norm)
            initial_v = v
            if self.action == 'energy':
                v = v + fluct*(torch.sqrt(1+orthogonal.square().sum(axes,keepdim=True)/norm)-1)
            elif self.action == 'minus':
                v = v - orthogonal
            else:
                v = v + orthogonal
            self.applied_pulse = v - initial_v
        self.h = (b if self.action == 'open' else v).contiguous()
        return v.contiguous(), fields

    @torch.inference_mode()
    def forecast(self, x, horizon, gains):
        if x.ndim != 5 or tuple(x.shape[1:]) != (2, 20, 32, 64) or horizon % 20 or not 20 <= horizon <= 960:
            raise ValueError('expected [batch,2,20,32,64] and a multiple of 20 up to 960')
        match = self.base.system.bg.templates.context(x)
        self.initialize(x, match, horizon)
        if self.action == 'prior':
            return self.background + self.state.transient(0, horizon)
        out = []
        for t in range(0, horizon, 20):
            b = self.base.system.base(self.h.contiguous())
            out.append(self.step(t, b, gains)[0])
            if self.action == 'prior_after_first':
                if horizon > 20:
                    out.append(self.background + self.state.transient(20, horizon-20))
                break
        return torch.cat(out, dim=2)


@torch.inference_mode()
def fit(modes, seed):
    start = time.perf_counter()
    horizon = 400
    data = Episodes('dipred', 'fit')
    base = FieldPath('dipred')
    sources = inputs()
    models = [Airfoil(base, sources, m, seed) for m in modes]
    tensors = torch.zeros(len(modes), 4, 2, 2, device='cuda')
    normal = tensors.double().clone()
    rhs = normal.clone()
    cross = normal[..., 0].clone()
    regional = all(model.regional for model in models)
    if regional != any(model.regional for model in models):
        raise ValueError('calibrate global and regional methods in separate runs')
    if regional:
        moments = RegionalMoments(len(models), models[0].spatial)
        tensors = moments.rhs.float().clone()
    cache = []
    for batch in groups(data.cases(horizon, 'fit', seed), 4):
        x = data.load(batch, 0)
        match = base.system.bg.templates.context(x, [r['group'] for r in batch])
        assert sources[1]['files'] == [r['file'] for r in data.rows]
        states = []
        for model in models:
            model.initialize(x, match, horizon)
            curve = None if model.mode == 'simple' else model.state.trajectory.cpu()
            states.append((model.background, curve))
        cache.append((batch, match[3], match[:2], states))
    for epoch in range(3):
        for batch, ref, donors, states in cache:
            fields = data.load(batch, horizon)
            x = fields[:, :, :20].contiguous()
            sample_weight = x.square().mean((1, 2, 3, 4), keepdim=True).clamp_min(1.e-10).reciprocal()
            for model, (background, curve) in zip(models, states):
                model.x = model.h = x
                model.ref = ref
                model.donors = donors
                model.background = background
                if curve is not None:
                    model.state.trajectory = curve.cuda()
            for t in range(0, horizon, 20):
                truth = fields[:, :, 20+t:40+t]
                # At zero gains every arm follows exactly the unmodified half-amplitude policy.
                shared = epoch == 0 and all(m.action != 'open' and not m.wave for m in models)
                active = models[:1] if shared else models
                h = torch.cat([m.h for m in active]).contiguous()
                xx = x.repeat(len(active), 1, 1, 1, 1)
                rr = ref.repeat(len(active), 1, 1, 1, 1)
                b = base.system.base(h)
                p = base.system.center(xx, h, b, rr, t)
                p = b + base.flat(xx, h, b, t, rr, p-b)
                candidates = list(zip(b.split(len(x)), p.split(len(x))))
                if shared:
                    candidates *= len(models)
                for i, (model, (bi, center)) in enumerate(zip(models, candidates)):
                    _, features = model.step(t, bi, tensors[i], center)
                    error = truth - center
                    if model.applied_pulse is not None:
                        error = error - model.applied_pulse
                    if regional:
                        moments.add(i, phase(t), features, error, sample_weight)
                        continue
                    bg, ac = features
                    # The conditional transient may have a nonzero window mean, so retain the cross term.
                    j = phase(t)
                    axes = (0, 2, 3, 4)
                    normal[i,j,:,0] += (bg.square()*sample_weight).sum(axes) * 20
                    normal[i,j,:,1] += (ac.square()*sample_weight).sum(axes)
                    cross[i,j] += (bg*ac*sample_weight).sum(axes)
                    rhs[i,j,:,0] += (bg*error*sample_weight).sum(axes)
                    rhs[i,j,:,1] += (ac*error*sample_weight).sum(axes)
        if regional:
            tensors = moments.solve()
        else:
            a, d = normal.unbind(-1)
            gram = torch.stack((a, cross, cross, d), -1).reshape(*a.shape, 2, 2)
            ridge = .08 * normal + .004 * normal.mean(-1, keepdim=True) + 1.e-8
            tensors = torch.linalg.solve(gram + torch.diag_embed(ridge), rhs.unsqueeze(-1)).squeeze(-1).float().clamp(-.5, 1.)
        for i, mode in enumerate(modes):
            torch.save(dict(w=tensors[i].cpu(), epoch=epoch, seed=seed, mode=mode, modes=modes,
                            origins=sum(len(b) for b, _, _, _ in cache), seconds=time.perf_counter()-start),
                       checkpoint(mode, seed))
        print('airfoil prefix posterior', modes, 'fit', epoch, round(time.perf_counter()-start, 1), flush=True)


class FourierBase:
    def __init__(self, seed):
        self.base = fourier.load('naca', seed)
        self.bg = Background()
        self.flat = Policy('flat', 42)
        self.system = self

    def center(self, x, h, b, ref, t):
        return b + self.bg.correction(x, h, b, t, ref[:, :, :1])


@torch.inference_mode()
def baseline(base, x, horizon, mode, legacy=None):
    if mode == 'gain_separate':
        gain, previous_weights = legacy
        ref = gain.field.system.reference(x,horizon)
        scale = x.square().mean((1,2,3,4)).sqrt().clamp_min(1.e-8)
        h=x
        parts=[]
        for t in range(0,horizon,20):
            h,_=gain.step(x,h,ref[:,:,t:t+20],t,scale,None,previous_weights)
            parts.append(h)
        return torch.cat(parts,dim=2)
    if mode == 'mean':
        return x.mean(2,keepdim=True).expand(-1,-1,horizon,-1,-1)
    h = x
    ref = base.system.bg.memory(x) if mode in ('flat', 'background', 'naca_direction') else None
    if mode=='naca_direction':
        legacy.initialize(x,ref,horizon)
    if mode in ('previous_plus', 'previous_center'):
        legacy.begin(x, horizon)
    blocks = []
    for t in range(0, horizon, 20):
        b = base.system.base(h.contiguous())
        if mode in ('previous_plus', 'previous_center'):
            v = legacy.issue(b, h, t, mode.split('_')[1])
        elif mode=='naca_direction':
            c=base.system.bg.correction(x,h,b,t,ref)
            v=b+legacy(x,h,b,t,ref,c)
        elif ref is not None:
            v = base.system.center(x, h, b, ref, t)
            if mode == 'flat':
                v = b + base.flat(x, h, b, t, ref, v-b)
        else:
            v = b
        h = v.contiguous()
        blocks.append(h)
    return torch.cat(blocks, dim=2)


@torch.inference_mode()
def score(modes, seed, role, horizon, layout, operator, backbone_seed):
    data = Episodes('dipred', role)
    samples = evaluation_cases(data, horizon, layout, role)
    if not samples:
        raise ValueError('no full-length releases')
    base = FieldPath('dipred') if operator == 'dipred' else FourierBase(backbone_seed)
    legacy = historical.load('naca', backbone_seed) if operator == 'foil_fno' else None
    old_direction = Intervention('plus',42) if 'naca_direction' in modes else None
    old_gain = None
    if 'gain_separate' in modes:
        gain = Gain('dipred','separate',42,Library('dipred'))
        gain.field.system.base = base.system.base
        old_gain = (gain,torch.load(wpath('dipred','separate',42,42),map_location='cuda')['moments'])
    sources = inputs()
    basis = torch.load(ROOT/'weights/gain_bank_dipred.pt', map_location='cuda')['basis'][:, :2].contiguous()
    for mode in modes:
        standard = mode in ('native', 'flat', 'background', 'mean', 'previous_plus', 'previous_center','naca_direction','gain_separate')
        label = mode if standard else 'posterior_'+mode
        if mode.startswith('previous_') and legacy is None:
            raise ValueError('this historical control is defined for the NACA FNO')
        model = None if standard else Airfoil(base, sources, mode, seed)
        weight_mode = mode.split('__',1)[-1] if model is not None and model.action in ('reverse','minus','drop','energy','prior_after_first') else mode
        weight = None if standard or model.action == 'prior' else torch.load(checkpoint(weight_mode, seed), map_location='cuda')['w']
        out = []
        for batch in groups(samples, 4):
            x = data.load(batch, 0).contiguous()
            if standard:
                resource = {'naca_direction':old_direction,'gain_separate':old_gain}.get(mode,legacy)
                v = baseline(base, x, horizon, mode, resource)
            else:
                v = model.forecast(x, horizon, weight)
            if not torch.isfinite(v).all():
                raise ValueError('nonfinite forecast')
            future = data.load(batch, horizon)[:, :, 20:]
            for t in range(0, horizon, 20):
                y = future[:, :, t:t+20]
                pred = v[:, :, t:t+20]
                record(out, operator, seed, role, label, batch, t, pred, y)
                extra = components(x, y, pred, basis, future[:, :, t-1] if t else x[:, :, -1],
                                   v[:, :, t-1] if t else x[:, :, -1])
                for row, metrics in zip(out[-len(batch):], extra):
                    row.update(metrics)
        table = pd.DataFrame(out)
        table['backbone_seed'] = backbone_seed
        table['calibration_backbone'] = 'dipred'
        dest = ROOT/'results/matched'/f'{operator}_{role}_{horizon}_{layout}_b{backbone_seed}_c42_s{seed}_{label}.csv.gz'
        with tempfile.NamedTemporaryFile(dir=dest.parent, suffix='.csv.gz', delete=False) as temp:
            pending = temp.name
        try:
            table.to_csv(pending, index=False)
            os.replace(pending, dest)
        finally:
            if os.path.exists(pending):
                os.remove(pending)
        print('prefix posterior', mode, role, horizon, len(samples), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=['fit', 'score'])
    mechanisms = ('ordered','exchangeable','simple','static','region_ordered','region_exchangeable','region_simple',
                  'region_static','region_transport','coherent','coherent_exchangeable','coherent_plain','coherent_amplitude','coherent_fixed','region_coherent','region_coherent_exchangeable',
                  'region_coherent_plain','region_coherent_amplitude','region_coherent_fixed','coherent_fixed_exchangeable','region_coherent_fixed_exchangeable')
    primary_modes = ('ordered','region_ordered','coherent','region_coherent','coherent_fixed','region_coherent_fixed')
    mechanisms = tuple(mechanisms) + tuple('wave_'+m for m in mechanisms if m != 'static')
    primary_modes = primary_modes + tuple('wave_'+m for m in primary_modes)
    interventions = [a+'__'+m for m in primary_modes for a in ('open','static','reverse','prior','prior_after_first','minus','energy','drop')]
    standards = ['native','flat','background','mean','previous_plus','previous_center','naca_direction','gain_separate']
    parser.add_argument('--arms', nargs='+', choices=list(mechanisms)+interventions+standards,
                        default=['ordered','exchangeable','simple'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--role', choices=['dev','test'], default='dev')
    parser.add_argument('--layout', choices=['original','grid'], default='original')
    parser.add_argument('--horizon', type=int, default=400)
    parser.add_argument('--operator', choices=['dipred','foil_fno'], default='dipred')
    parser.add_argument('--backbone-seed', type=int, choices=[7,42,109], default=42)
    args = parser.parse_args()
    if args.operator == 'dipred' and args.backbone_seed != 42:
        parser.error('DiPred uses its single packaged checkpoint')
    configure('cuda')
    if args.task == 'fit':
        trainable = list(mechanisms) + [a+'__'+m for m in primary_modes for a in ('open','static')]
        if args.operator != 'dipred' or any(m not in trainable for m in args.arms):
            parser.error('calibration uses the original DiPred and previously defined correction modes')
        fit(args.arms, args.seed)
    else:
        score(args.arms, args.seed, args.role, args.horizon, args.layout, args.operator, args.backbone_seed)
