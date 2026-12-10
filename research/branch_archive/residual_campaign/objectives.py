"""Matched endpoint-score fine-tuning of the released conditional correlated transport."""
import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from common import load
from fit_state import device, probability
from fit_transport import prepare
from law import Law
from queries import query
from scoring import empirical_crps
from transport import draw, load_flow

ROOT = Path(__file__).resolve().parent


def fair(observed, draws):
    ordered = draws.sort(0).values
    k = len(ordered)
    weights = (2 * torch.arange(k, device=draws.device) - k + 1).to(draws.dtype)
    dispersion = (ordered * weights.view(k, *[1] * observed.ndim)).sum(0) / (k * (k - 1))
    return (draws - observed).abs().mean(0) - dispersion


def regions(fields, rng):
    # Uniform channel, location and lead. Box sizes specified before outcome access.
    summaries = []
    for _ in range(4):
        c = int(rng.integers(2))
        dt, dy, dx = [int(rng.choice(a)) for a in [[3, 6, 9], [4, 7, 12], [5, 9, 14]]]
        means = []
        for _ in range(2):
            t, y, x = [int(rng.integers(n - w + 1)) for n, w in zip([20, 32, 64], [dt, dy, dx])]
            block = fields[..., c, t:t+dt, y:y+dy, x:x+dx]
            means.append(block.mean((-3, -2, -1)))
        summaries.extend([means[0], means[0] - means[1], block.abs().amax((-3, -2, -1))])
    return torch.stack(summaries, -1)


def terminal(net, z, scale, start):
    enc = net.encode(z, scale).repeat(len(start), 1, 1, 1)
    h = (start / scale).flatten(0, 1)
    for t in (.25, .75):
        q = math.sqrt(t*t + (1-t)**2)
        h = h + net.adjustment(h*q, h.new_full((len(h),), t), enc) / (2*q)
    return h.reshape_as(start) * scale


@torch.no_grad()
def validate(net, law, data, unit):
    z, s, a, rows = data
    vals = []
    for j in range(0, len(z), 4):
        sl = slice(j, j+4)
        prior = law.sample(s[sl], 32, torch.Generator(device='cuda').manual_seed(7092+j))
        predicted = query(draw(net,z[sl],s[sl],prior,2))[..., :3]
        truth = query(a[sl]*s[sl])[..., :3]
        vals.extend((empirical_crps(predicted, truth)/unit[:3]).mean(-1).tolist())
    return float(np.dot(probability(rows), vals))


def train(arm, seed, steps):
    device()
    start_time = time.monotonic()
    torch.manual_seed(seed)
    law = Law('separable')
    train_data = prepare('fit',law)
    valid = prepare('source_selection',law)
    z, s, a, rows = train_data
    net = load_flow('correlated').requires_grad_(True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.00012, weight_decay=0.0001)
    unit=torch.load(ROOT.parent/'conditional_residual_transport/audit_scalar.pt')['query_unit'].cuda()
    indices = np.random.default_rng(seed).choice(len(z), (steps,4),p=probability(rows))
    rng = np.random.default_rng(seed + 3410)
    noise = torch.Generator(device='cuda').manual_seed(seed + 323)
    # Query weights are constants in standardized coordinates, shared across arms.
    # Use a common legal conditional scale per window for positivity and transfer.
    tag = f'objective_{arm}_{seed}'
    history = []
    best = float('inf')
    for step in range(steps+1):
        if step % 150 == 0 or step == steps:
            score = validate(net, law, valid, unit)
            if score < best:
                best = score
                torch.save(dict(state=net.state_dict(),step=step,arm=arm,seed=seed,score=score), ROOT/(tag+'.pt'))
            print(tag,step,score,flush=True)
        else:
            score = None
        if step == steps:
            history.append(dict(step=step,source_q123=score,loss=None,grad=None,seconds=time.monotonic()-start_time))
            break
        ix = indices[step]
        scale = s[ix]
        truth = a[ix]*scale
        obs_stat = scale.mean((1,2,3,4))
        prior = law.sample(scale,4,noise)
        pred = terminal(net,z[ix],scale,prior)
        if step == 0:
            with torch.no_grad():
                error = (pred-draw(net,z[ix],scale,prior,2)).abs().max().item()
                assert error < 2e-6,error
        marginal = (fair(truth,pred)/scale).mean()
        # Both arms draw the same boxes. Differentiated only for the joint arm.
        regions_all = regions(torch.cat((truth[None],pred)),rng)
        joint = (fair(regions_all[0],regions_all[1:])/obs_stat[:,None]).mean()
        loss = marginal if arm == 'local' else (marginal + joint)/2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0))
        assert math.isfinite(grad) and grad>0
        opt.step()
        history.append(dict(step=step,source_q123=score,loss=float(loss.detach()),grad=grad,seconds=time.monotonic()-start_time))
        if step % 150 == 0:
            with (ROOT/(tag+'_curve.csv')).open('w') as f:
                w=csv.DictWriter(f, fieldnames=history[0]); w.writeheader(); w.writerows(history)
    with (ROOT/(tag+'_curve.csv')).open('w') as f:
        w=csv.DictWriter(f, fieldnames=history[0]); w.writeheader(); w.writerows(history)


def restored(arm, seed):
    model=load_flow('correlated')
    data=torch.load(ROOT/f'objective_{arm}_{seed}.pt')
    model.load_state_dict(data['state'])
    return model


@torch.inference_mode()
def evaluate(seed, roles):
    import pandas as pd
    from evaluate_v2 import Evaluator
    device()
    scorer=Evaluator('campaign')
    law=scorer.priors['separable']
    models = {'C_'+a:restored(a,seed) for a in ['local','joint']}
    models['C_initial']=load_flow('correlated')
    for role in roles:
        data=load(role)
        for j in range(0,len(data['rows']),2):
            sl=slice(j,j+2)
            z=data['z'][sl].cuda()
            s=law.scale(z)
            prior=law.sample(s,32,torch.Generator(device='cuda').manual_seed(15004+j))
            meta=[dict(split=role,seed=seed,**row) for row in data['rows'][sl]]
            for name,net in models.items():
                scorer.ensemble(meta,name,draw(net,z,s,prior,2),data['e'][sl].cuda(),[32])
        for group,results in [('queries',scorer.out),('fields',scorer.fields)]:
            pd.DataFrame(results).to_csv(ROOT/f'objective_{seed}_{role}_{group}.csv.gz',index=False)
            results.clear()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=['local','joint','score'])
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--steps',type=int,default=900)
    a=p.parse_args()
    if a.arm=='score':
        evaluate(a.seed,['source_selection','development','historical'])
    else:
        train(a.arm,a.seed,a.steps)
