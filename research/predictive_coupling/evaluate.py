"""Issue full blocks causally, then score in physical units. Run with ordered_feedback/env.sh."""
import argparse
import hashlib
import json
import pandas as pd
import torch
from research.physical_state.data import Bases, ROLES, common_windows
from research.physical_state.score import Scores
from .fit import ARMS as NEURAL, OUT, load, tapes
from .spectrum import ARMS as SPECTRAL, Spectrum

SEEDS = (42, 7, 109)
KEYS = ['arm', 'file', 'start', 're', 'aoa', 'block', 'channel']


def models(protocol):
    result = {'reference': None}
    for arm in NEURAL:
        for seed in SEEDS:
            result[f'{arm}/{seed}'] = load(protocol, arm, seed)
    result.update({arm: Spectrum(protocol, arm) for arm in SPECTRAL})
    return result


def correct(model, h, r, b, p, j, rows):
    if model is None:
        return p
    if isinstance(model, Spectrum):
        return model.issue(h, r, b, p, j, rows)
    return model.issue(h, r, b, p, j)


class Stream:
    def __init__(self, base, protocol, initial, model, rows, tape=None):
        if protocol not in ('A', 'B') or (tape is not None and protocol != 'B'):
            raise ValueError('Invalid protocol or tape')
        self.h = self.initial = initial.contiguous().clone()
        self.base, self.protocol, self.model, self.rows = base, protocol, model, rows
        self.tape = tape
        self.stack = base.stack(len(initial), 'stack') if protocol == 'B' and tape is None else None
        self.r = torch.zeros_like(self.h)
        self.pending = False
        self.j = 0

    @torch.no_grad()
    def issue(self):
        if self.pending or self.j >= 9:
            raise RuntimeError('Outstanding observation or trajectory end')
        if self.tape is None:
            self.b = self.base.e.native(self.h.contiguous())
            p = (self.stack.issue(self.h) if self.stack is not None else
                 self.base.issue('affine_mask', self.initial, self.h, self.j))
        else:
            self.b, p = self.tape[:, self.j].unbind(1)
        pred = correct(self.model, self.h, self.r, self.b, p, self.j, self.rows)
        self.j += 1
        if self.protocol == 'A':
            self.h = pred.detach().clone()
            self.r = self.h - self.b
        else:
            self.pending = True
        return pred

    @torch.no_grad()
    def reveal(self, y):
        if not self.pending or self.protocol != 'B':
            raise RuntimeError('Reveal requires a complete pending B publication')
        if y.shape != self.h.shape or not torch.isfinite(y).all():
            raise ValueError('Invalid observation')
        self.h = y.detach().clone()
        self.r = self.h - self.b
        if self.stack is not None:
            self.stack.reveal(self.h)
        self.pending = False


def extra(p, y, previous_p, previous_y):
    x, z = p.double(), y.double()
    a = torch.fft.fft2(x - x.mean(2, keepdim=True), norm='ortho')
    b = torch.fft.fft2(z - z.mean(2, keepdim=True), norm='ortho')
    phase = (2 * (a.abs() * b.abs() - (a.conj() * b).real)).clamp_min(0).mean((2,3,4))
    error = x - z
    d = error[:,:,1:] - error[:,:,:-1]
    jump = error[:,:,0] - (previous_p - previous_y).double()
    return torch.stack([phase, d.square().mean((2,3,4)), jump.square().mean((2,3))], -1).cpu().numpy()


@torch.no_grad()
def evaluate(base, proto, role, mode, arms):
    if mode == 'long' and proto == 'A':
        from .rollout import run
        run([role])
        return
    uv, rows, pair = tapes(role, proto)
    scores = Scores(rows)
    cols = ['phase_dynamic', 'increment', 'boundary']
    extras = []
    if mode == 'short':
        # All methods see identical input histories and target windows for paired mechanism probes.
        summaries = []
        for i, j, h, r, b, p, y in common_windows(uv, pair, proto):
            group = rows[i:i+len(h)]
            for arm, model in arms.items():
                q = correct(model, h, r, b, p, j, group)
                e = (q-y).double()
                total = e.square().mean((1,2,3,4))
                dyn = (e-e.mean(2,keepdim=True)).square().mean((1,2,3,4))
                for row, val in zip(group, torch.stack([total,dyn],1).cpu().tolist()):
                    summaries.append([arm,row['file'],row['start'],j+1,*val])
        pd.DataFrame(summaries, columns=['arm','file','start','block','mse','dynamic']).to_csv(
            OUT/f'short-{role}-{proto}.csv.gz', index=False)
        return
    for i in range(0, len(rows), 5):
        seq = uv[i:i+5]
        first = seq[:,:,:20].cuda()
        group = rows[i:i+len(first)]
        current_tape = pair[i:i+len(first)].cuda() if proto == 'B' else None
        for arm, model in arms.items():
            stream = Stream(base, proto, first, model, group, current_tape)
            issued = []
            for j in range(9):
                issued.append(stream.issue())
                if proto == 'B':
                    stream.reveal(seq[:,:,20*j+20:20*j+40].cuda())
            previous_p = previous_y = first[:,:,-1]
            for j, pred in enumerate(issued):
                y = seq[:,:,20*j+20:20*j+40].cuda()
                scores.add(i,j,arm,pred,y,first)
                values = extra(pred,y,previous_p,previous_y)
                extras.extend(values.reshape(-1,3).tolist())
                previous_p,previous_y = pred[:,:,-1],y[:,:,-1]
    blocks = pd.DataFrame(scores.blocks,columns=KEYS+scores.keys)
    blocks[cols] = extras
    blocks.to_csv(OUT/f'long-{role}-{proto}-blocks.csv.gz',index=False,float_format='%.10g')
    pd.DataFrame(scores.frames,columns=KEYS+['frame','mse']).to_csv(
        OUT/f'long-{role}-{proto}-frames.csv.gz',index=False,float_format='%.10g')


@torch.no_grad()
def verify(base):
    uv, rows, pair = tapes('selection','B')
    first = uv[:1,:,:20].cuda()
    model = Spectrum('B', 'spectral')
    real = Stream(base,'B',first,model,rows[:1])
    cached = Stream(base,'B',first,model,rows[:1],pair[:1].cuda())
    deferred, changed, errors = [], [], []
    alt = Stream(base,'B',first,model,rows[:1])
    for j in range(9):
        a, b, c = real.issue(), cached.issue(), alt.issue()
        errors.append(float((a-b).abs().max()))
        frozen = a.clone()
        if j == 0:
            try:
                real.issue()
            except RuntimeError:
                deferred.append(True)
            else:
                raise AssertionError('missing reveal guard')
        y = uv[:1,:,20*j+20:20*j+40].cuda()
        real.reveal(y); cached.reveal(y)
        alt.reveal(y + .01 if j == 7 else y)
        changed.append(float((a-c).abs().max()))
        assert torch.equal(a,frozen)
    assert max(errors) < 2e-4 and max(changed[:8]) == 0 and changed[-1] > 0
    a = Stream(base,'A',first,Spectrum('A','spectral'),rows[:1])
    try:
        a.reveal(first)
    except RuntimeError:
        pass
    else:
        raise AssertionError('invalid A reveal')
    (OUT/'causality.json').write_text(json.dumps(dict(B_live_vs_cache_max_per_block=errors,
        B_changed_reveal8_per_block=changed, B_pending_guard=bool(deferred), A_reveal_rejected=True),indent=2)+'\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode',choices=['short','long','verify'])
    ap.add_argument('roles',nargs='*')
    ap.add_argument('--protocol', choices=('A','B','both'), default='both')
    args = ap.parse_args()
    base = Bases() if args.mode == 'verify' else None
    if args.mode == 'verify':
        verify(base)
    else:
        for proto in ('AB' if args.protocol == 'both' else args.protocol):
            if args.mode == 'long' and proto == 'A':
                from .rollout import run
                run(args.roles or ROLES)
                continue
            arms = models(proto)
            for role in args.roles or ROLES:
                evaluate(base,proto,role,args.mode,arms)
                print(args.mode,role,proto,flush=True)
