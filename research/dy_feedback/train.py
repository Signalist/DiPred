"""Matched stage-B continuations. Inference always uses the published cold rollout."""
import argparse
import hashlib
import time

import torch

from ..dy_residual.data import normalized, pilot_rows, save_torch, sync
from ..dy_residual.train import CONFIG, batches, optimizer_for, valid_mse
from .common import OUT, SCHEDULE, cache, digest, read_json, save_json, setup, source

ARMS = ('A-teacher','A-self','B-each','B-single')


def objective(model, arm, h, b, target):
    ic, fc = model.encode(h, b)
    zero = model.zero_state(b)
    if arm.startswith('A-'):
        with torch.no_grad():
            if arm == 'A-teacher':
                states = [model.interpolator.at(ic, target[:,:,-1], j) for j in SCHEDULE]
            else:
                states = model.rollout((ic, fc.detach()), zero, SCHEDULE).states
        estimates = [model.forecaster.frame(fc, state.detach(), b.new_full((len(b),), j))
                     for j, state in zip(SCHEDULE, states)]
        loss = torch.stack([(e-target[:,:,-1]).square().mean() for e in estimates]).mean()
    else:
        schedule = [0] if arm == 'B-single' else SCHEDULE
        trace = model.rollout((ic,fc), zero, schedule)
        estimates = trace.endpoints
        loss = torch.stack([(model.interpolator.trajectory(ic,e)-target).square().mean()
                            for e in estimates]).mean()
    return loss, estimates


def fit(phase, seed, arm):
    directory = OUT / phase / str(seed)
    directory.mkdir(exist_ok=True, parents=True)
    model, mean, scale = source(seed, 'stage-B', phase)
    frozen = arm != 'B-each-joint'
    model.interpolator.requires_grad_(not frozen)
    initial = {k:v.clone() for k,v in model.interpolator.state_dict().items()}
    opt = optimizer_for(model)
    values, cases = cache('fit')
    valid, vc = cache('selection')
    if phase == 'pilot':
        ids = pilot_rows(cases, 'fit')
        values = tuple(x[ids] for x in values)
        valid = tuple(x[pilot_rows(vc,'selection')] for x in valid)
    data = normalized(values,mean,scale)
    schedule = [0] if arm == 'B-single' else SCHEDULE
    steps = 80 if phase == 'pilot' else 600
    order = batches(seed+1103,len(values[0]),steps)
    hasher = hashlib.sha256()
    for ids in order:
        hasher.update(bytes(ids.tolist())+b'\xff')
    trace = []
    sync('cuda')
    started = time.perf_counter()
    for i, ids in enumerate(order,1):
        h,b,target = (x[ids] for x in data)
        opt.zero_grad(set_to_none=True)
        loss, estimates = objective(model,arm,h,b,target)
        if i == 1:
            gradients = torch.autograd.grad(loss, estimates, retain_graph=True)
            grad_norms = [v.norm().item() for v in gradients]
            assert min(grad_norms)>0
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['gradient_clip'], error_if_nonfinite=True)
        opt.step()
        if i == 1 or i%50==0 or i==steps:
            trace.append([i,loss.item()])
    sync('cuda')
    seconds = time.perf_counter()-started
    if frozen:
        assert all(torch.equal(t, initial[k]) for k,t in model.interpolator.state_dict().items())
    path = directory / (arm+'.pt')
    save_torch(path, dict(model=model.state_dict(),mean=mean.cpu(),scale=scale.cpu()))
    validation = valid_mse(model,valid,mean,scale,schedule)
    save_json(path.with_suffix('.json'), dict(arm=arm, seed=seed, steps=steps, seconds=seconds,
              windows=sum(map(len,order)), batch_order_sha256=hasher.hexdigest(), trace=trace,
              validation=validation, normalized_endpoint_grad_norms=grad_norms, checksum=digest(path)))
    print(phase, seed, arm, validation, seconds, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase',choices=['pilot','formal'])
    parser.add_argument('seed',type=int)
    parser.add_argument('arms',nargs='*', default=ARMS)
    args=parser.parse_args()
    setup()
    for arm in args.arms:
        fit(args.phase,args.seed,arm)
