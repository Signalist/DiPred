"""Physical error decomposition on complete trajectories for each decoded candidate."""
import argparse
import numpy as np
import pandas as pd
import torch

from ..dy_residual.data import read_json
from ..dy_residual.train import load_model, residual
from .common import DEVICE, CFG, OLD, OUT, dataset, old_weight, schedule, setup


def decomposition(target, before, after):
    # Convert the fields before subtraction so the energy identity holds in fp64.
    error = target - before
    update = after - before
    dims = (1,3,4)
    old = error.square().mean(dims)
    new = (target-after).square().mean(dims)
    direction = 2*(error*update).mean(dims)
    energy = update.square().mean(dims)
    net = old - new
    torch.testing.assert_close(direction-energy, net, atol=1e-17, rtol=1e-10)
    return torch.stack((old,new,direction,energy,net),-1).cpu().numpy()


@torch.no_grad()
def measure(seed, arm, weights, simple, values, cases, times):
    device = values[0].device
    model, mean, scale = load_model(weights, arm, device)
    baseline, mu, sd = simple
    collected = {}
    for h,b,y in zip(*(v.split(8) for v in values)):
        target = y.double()-b.double()
        direct = (residual(baseline,(h-mu)/sd,(b-mu)/sd,None)*sd).double()
        zero = torch.zeros_like(target)
        contexts = model.encode((h-mean)/scale,(b-mean)/scale)
        trace = model.rollout(contexts,model.zero_state(b),times)
        paths = [(model.interpolator.trajectory(contexts[0],e)*scale).double() for e in trace.endpoints]
        edges = [('Native','SimpleRes',zero,direct),('SimpleRes','final',direct,paths[-1])]
        for k,pred in enumerate(paths):
            edges.append(('Native',f'F{k+1}',zero,pred))
            if k:
                edges.append((f'F{k}',f'F{k+1}',paths[k-1],pred))
        for src,dst,a,c in edges:
            collected.setdefault((src,dst),[]).append(decomposition(target,a,c))
    rows = []
    for (src,dst), blocks in collected.items():
        stats = np.concatenate(blocks)
        for file in sorted(set(c['file'] for c in cases)):
            ids = [i for i,c in enumerate(cases) if c['file'] == file]
            for lead,(old,new,direction,energy,net) in enumerate(stats[ids].mean(0),1):
                denom = np.sqrt(old*energy)
                cosine = direction/(2*denom) if min(old,energy)>CFG['rms_floor']**2 else np.nan
                rows.append((seed,arm,src,dst,file,cases[ids[0]]['group'],lead,old,new,direction,energy,net,cosine))
    return pd.DataFrame(rows,columns='seed arm src dst file re lead before after direction energy net cosine'.split())


def analyze(protocol, previous):
    out = OUT/protocol
    out.mkdir(parents=True,exist_ok=True)
    frames = []
    for role in ('fit','selection'):
        values,cases = dataset(protocol,role)
        if previous:
            values = tuple(x.cuda() for x in values)
        for seed in CFG['seeds']:
            if previous:
                arms = read_json(OLD/'formal'/str(seed)/'fit.json')['methods']
                weights = {m:old_weight(seed,r['selected']) for m,r in arms.items()}
            else:
                folder = out/str(seed)
                weights = {m:folder/(m+'.pt') for m in read_json(folder/'training.json')['methods']}
            simple = load_model(weights.pop('SimpleRes'),'SimpleRes',values[0].device)
            for arm,path in weights.items():
                times = (CFG['single'] if arm=='IF-single' else CFG['loop']) if previous else schedule(arm)
                df = measure(seed,arm,path,simple,values,cases,times)
                frames.append(df.assign(role=role))
        print('decomposed',protocol,role,flush=True)
    df = pd.concat(frames)
    name = 'previous' if previous else 'selected'
    df.to_csv(out/f'{name}-trajectory-lead.csv.gz',index=False)
    sums = df.groupby(['role','arm','src','dst'])[['before','after','direction','energy','net']].mean()
    sums['cosine'] = sums.direction / (2*np.sqrt(sums.before*sums.energy)).where(
        (sums.before>CFG['rms_floor']**2)&(sums.energy>CFG['rms_floor']**2))
    sums.to_csv(out/f'{name}-rounds.csv')
    print(sums.query("src == 'F3'").to_string(),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('protocol',choices=['cross','same'])
    parser.add_argument('--previous',action='store_true')
    args = parser.parse_args()
    setup()
    analyze(args.protocol,args.previous)
