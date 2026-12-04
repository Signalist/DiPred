"""Registration and physically matched memory reads for the age experiment."""
from pathlib import Path
import numpy as np
import torch
from research.window_transfer import common as parent
from research.window_transfer.model import Increment,predict_increment

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
CACHE=parent.CACHE.parent/'memory-age'
ARMS=('oldB','map','tail','GF')


def register():
    proto=parent.read_json(HERE/'protocol.json')
    inventory=parent.read_json(parent.OUT/'panels.json')
    used={(r['domain'],r['file']) for r in inventory['selected']+inventory['previously_catalogued_transfer']}
    chosen=[]
    for group in ('cylinder','controlled_cylinder'):
        rows=sorted((r for r in inventory['inventory'] if r['domain']==group and (group,r['file']) not in used
                     and r['stride']==4 and r['frames']>=820),
                    key=lambda r:(float(r['file'].split('_')[0].split('.')[0]),r['file']))
        chosen.extend(rows[i] for i in np.linspace(0,len(rows)-1,12).round().astype(int))
    assert len(set((r['domain'],r['file']) for r in chosen))==24
    parent.save_json(OUT/'registration.json',dict(parent=proto['parent'],protocol=parent.digest(HERE/'protocol.json'),
                     inventory=parent.digest(parent.OUT/'panels.json'),chosen=chosen))


def model(arm):
    return Increment('map' if arm=='tail' else arm).to(parent.DEVICE)


def delta(net,arm,h,b,mb,mr,valid,clock,intervention=None):
    if arm=='tail':
        mr=mr[:,-1:].mean(3,keepdim=True).expand_as(mr)
    return predict_increment(net,h,b,mb,mr,valid,clock,intervention=intervention)


def variability(r):
    m=r.double()
    power=m.square().mean((1,2,3,4,5))
    centered=m-m.mean((1,3),keepdim=True)
    return centered.square().mean((1,2,3,4,5))/power.clamp_min(1.e-30)


def path(arm,seed):
    return OUT/'fits'/arm/str(seed)


def restore(arm,seed):
    p=path(arm,seed);rec=parent.read_json(p/'fit.json')
    assert parent.digest(p/'best.pt')==rec['sha']
    net=model(arm)
    net.load_state_dict(torch.load(p/'best.pt',map_location=parent.DEVICE))
    return net.eval()
