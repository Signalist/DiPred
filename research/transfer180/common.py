"""Locations and immutable upstream dependencies shared by the experiments."""
from pathlib import Path
import os
import torch
from research.protocol180.paths import HERE as PARENT, ROOT, SOURCE, digest, git, load, save, sha
from research.protocol180.eval_protocol.engine import Native, Observations, episodes, host, setup
from research.protocol180.release.outer import install, sealed_model
from research.protocol180.train import DOMAINS, SEEDS

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get('TRANSFER180_CACHE', ROOT/'.cache/transfer180'))
RESULTS = HERE/'results'
PLOCK = PARENT/'results/outer-lock.json'

def parent_model(task, arm, seed):
    row = load(PLOCK)[task]['arms'][arm]
    path = PARENT/'results/checkpoints'/row['checkpoints'][str(seed)]
    if digest(path) != path.stem:
        raise ValueError('Parent checkpoint hash mismatch')
    install(task,row)
    return sealed_model(task,row['config'],seed,path)

def parent_route(task, arm):
    row = load(PLOCK)[task]['arms'][arm]
    return row.get('writeback',row['config']['writeback'])

def differentiable(native, history):
    """Execute the exact four denoisers with the published normalization, noise and sign."""
    native.calls += 1
    normalized = (history-native.mean)/native.std
    rollout = native.predictor.rollout.__wrapped__
    return rollout(native.predictor,normalized,seed=500000,sign=0)*native.std+native.mean

def training_scales(task,stage):
    return load(PARENT/'eval_protocol'/f'{task}-reference.json')['normalizers'][stage]

def data(stage):
    rows = episodes(stage)
    obs = [Observations(r) for r in rows]
    initial = torch.cat([o.h for o in obs])
    target = torch.stack([torch.cat([o.label(k) for o in obs]) for k in range(9)],1)
    return rows, initial, target
