"""Distill a fixed projector's scaling into three train-only scalars with no deployment eigensolver."""
import argparse
import json
import torch
from flow import Native
from spatial_subspace.common import Background, batches, issue
from spatial_subspace.patches import patches
from correct import stage
from .core import head, WEIGHTS
from .position import Location


@torch.no_grad()
def run(seed):
    net,bg,native,loc=head('A',seed),Background(),Native(),Location(seed)
    stats=torch.zeros(3,2,device='cuda',dtype=torch.float64)
    for rows,x in batches('train',[20,240],200):
        mu=bg.memory(x,[r['group'] for r in rows])
        for policy in (net, lambda x,h,b,t,m,c:c):
            for t,h,b,c,_ in issue(native,bg,x,mu,200,policy):
                d=patches(net(x,h,b,t,mu,c)-c)
                norm=d.square().sum((-1,-2)).sqrt()
                selected=(d@loc.prior[stage(t)]).square().sum((-1,-2)).sqrt()
                stats[stage(t),0]+=(norm*selected).double().sum()
                stats[stage(t),1]+=norm.double().square().sum()
    (WEIGHTS/f'distill_{seed}.json').write_text(json.dumps((stats[:,0]/stats[:,1]).tolist())+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',required=True)
    for seed in p.parse_args().seeds:run(seed)
