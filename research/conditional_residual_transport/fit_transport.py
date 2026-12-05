"""Matched real-window training of white- and correlated-source conditional flows."""
import argparse
import csv
import json
import time

import numpy as np
import torch
from common import load
from fit_state import device, probability
from law import Law
from transport import ROOT, ResidualVelocity, draw


def prepare(role, prior):
    data = load(role)
    z = data['z'].cuda()
    with torch.no_grad():
        s = torch.cat([prior.scale(x) for x in z.split(12)])
    return z, s, data['e'].cuda() / s, data['rows']


def batch_loss(net, z, s, end, start, t):
    t_field = t[:, None, None, None, None]
    xt = start.lerp(end, t_field)
    context = net.encode(z, s)
    prediction = net(xt, t, context)
    error = (end - start - prediction).square()
    return error.flatten(1).mean(1)


def optimizer(net):
    return torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)


def tiny_check(arm, data, prior):
    z, s, a, _ = data
    ix = [0, len(z) - 1]
    z, s, end = z[ix], s[ix], a[ix]
    rng = torch.Generator(device='cuda').manual_seed(570)
    e0 = prior.sample(s, 1, rng)[0]
    start = e0 / s
    t = z.new_tensor([.3, .7])
    torch.manual_seed(42)
    net = ResidualVelocity().cuda()
    equal = (draw(net, z, s, e0[None], 4)[0] - e0).abs().max().item()
    assert equal < 1e-6
    opt = optimizer(net)
    logs = []
    for step in range(101):
        loss = batch_loss(net, z, s, end, start, t).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = net.condition[0].weight.grad.norm().item()
        logs.append({'step': step, 'objective': loss.item(), 'condition_gradient': grad})
        if step < 100:
            opt.step()
    assert logs[1]['condition_gradient'] > 0
    assert logs[-1]['objective'] < logs[0]['objective'] * .8
    with (ROOT / f'flow_{arm}_tiny.json').open('w') as out:
        json.dump({'physical_prior_max_delta': equal, 'curve': logs}, out)


@torch.no_grad()
def validation_rows(net, data, pairs):
    z, s, target, _ = data
    values = []
    for start, t in pairs:
        values.append(torch.cat([
            batch_loss(net, z[ix:ix+8], s[ix:ix+8], target[ix:ix+8], start[ix:ix+8], t[ix:ix+8])
            for ix in range(0, len(z), 8)]))
    return torch.stack(values)


def train(arm, training, validation, prior, steps):
    z, s, target, rows = training
    zs, ss, _, vr = validation
    p = probability(rows)
    val_p = torch.tensor(probability(vr), device='cuda', dtype=torch.float32)
    order = np.random.default_rng(42).choice(len(z), (steps, 8), p=p)
    generator = torch.Generator(device='cuda').manual_seed(15942)
    vrng = torch.Generator(device='cuda').manual_seed(8241)
    pairs = [(prior.sample(ss, 1, vrng)[0] / ss,
              (torch.rand(len(zs), device='cuda', generator=vrng) + i) / 4)
             for i in range(4)]
    torch.manual_seed(42)
    net = ResidualVelocity().cuda()
    opt = optimizer(net)
    best, best_step = float('inf'), None
    clock = time.perf_counter()
    fields = ['step', 'seconds', 'train_velocity_mse', 'grad', 'condition_grad', 'val_velocity_mse',
              'val_t0', 'val_t1', 'val_t2', 'val_t3', 'lr']
    with (ROOT / f'flow_{arm}_train.csv').open('w', newline='') as output:
        log = csv.DictWriter(output, fieldnames=fields)
        log.writeheader()
        for step in range(steps+1):
            lr = .001 if step < 1600 else .00025
            row = {'step': step, 'lr': lr}
            if step % 150 == 0 or step == steps:
                strata = validation_rows(net, validation, pairs) @ val_p
                score = strata.mean().item()
                row.update({f'val_t{i}': x for i, x in enumerate(strata.tolist())})
                row['val_velocity_mse'] = score
                if score < best:
                    best, best_step = score, step
                    torch.save(dict(weights=net.state_dict(), step=step, arm=arm, loss=score),
                               ROOT / f'flow_{arm}_best.pt')
                print(arm, step, f'val={score:.6f}', 'best', best_step, flush=True)
                output.flush()
            if step < steps:
                ix = order[step]
                for g in opt.param_groups:
                    g['lr'] = lr
                start = prior.sample(s[ix], 1, generator)[0] / s[ix]
                t = torch.rand(len(ix), device='cuda', generator=generator)
                loss = batch_loss(net, z[ix], s[ix], target[ix], start, t).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
                row.update(train_velocity_mse=loss.item(), grad=grad.item(),
                           condition_grad=net.condition[0].weight.grad.norm().item())
                opt.step()
            row['seconds'] = time.perf_counter()-clock
            log.writerow(row)
    torch.save(dict(weights=net.state_dict(), arm=arm, step=steps), ROOT / f'flow_{arm}_last.pt')
    return {'best_step': best_step, 'best_loss': best, 'seconds': time.perf_counter()-clock}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=['white','correlated','both'], default='both')
    args = ap.parse_args()
    device()
    scale = Law('separable')
    tr, va = prepare('fit', scale), prepare('source_selection', scale)
    for arm in (['correlated','white'] if args.arm == 'both' else [args.arm]):
        prior = scale if arm == 'correlated' else Law('independent')
        tiny_check(arm, tr, prior)
        info = train(arm, tr, va, prior, 2400)
        with (ROOT / f'flow_{arm}_fit.json').open('w') as out:
            json.dump(info, out, indent=2)


if __name__ == '__main__':
    main()
