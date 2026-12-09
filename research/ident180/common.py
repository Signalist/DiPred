"""Shared immutable parent dependencies and local study paths."""
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from research.transfer180.common import (ROOT, SOURCE, Native, Observations, DOMAINS, SEEDS,
    episodes, setup, host, sha, digest, load, save, parent_model, training_scales)
from research.protocol180.session import Session
from research.transfer180.online import UNIT

HERE=Path(__file__).resolve().parent
RESULTS=HERE/'results'
CACHE=Path(os.environ.get('IDENT180_CACHE',ROOT/'.cache/ident180'))
PARENT=ROOT/'research/transfer180'
ORIGIN='ec98bb6b133dcb12529427b65a3f39ab00cbfaea'
REF={'A':'A2-spectral','B':'readout_cum'}
ARCHIVE=Path(os.environ.get('PIV_ARCHIVE',SOURCE.parents[1]/'OLD/DATASET-5PDE'))

def tick():
    torch.cuda.synchronize()
    return time.perf_counter()

def parameters(task,name,seed):
    return CACHE/'fits'/task/name/str(seed)

def rows(stage):
    return load(HERE/'protocol/numerical.json')['episodes'] if stage=='numerical' else episodes(stage)

def observe(row):
    if row['stage']!='numerical':return Observations(row)
    from .sources import External
    return External(row)

def source_hash():
    return {n:digest(ROOT/n) for n in ['reliability/checkpoints/current.pt','reliability/backbone.py',
        'reliability/networks.py','research/structured_residual/core.py','research/protocol180/session.py',
        'research/protocol180/eval_protocol/episodes.json']}

def cost(start,calls=0,**rest):
    return dict(seconds=tick()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,native_calls=calls,**rest)
