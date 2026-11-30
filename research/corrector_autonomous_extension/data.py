"""Separate scope for the resumed investigation, using the same signed identities."""
from pathlib import Path
from time import perf_counter

import torch
from reliability.backbone import configure
from research.corrector_autonomous_exploration import common as previous
from research.corrector_cross_window_spacetime import data as loader
from research.corrector_spacetime_validation.outer import subset
from research.corrector_residual_feedback.data import guard
from research.corrector_window_study.data import read_json, RAW
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_transfer_diagnosis.development import keyed_table
from research.corrector.run import sha

ROOT=previous.ROOT
OLD=previous.OUT
NAME='corrector_autonomous_extension'
OUT=ROOT/'results'/NAME
CACHE=ROOT/'.cache'/NAME
FIG=ROOT/'.User'/NAME


def subject():
    configure()
    for path in (OUT,CACHE,FIG,OUT/'checkpoints'):
        path.mkdir(exist_ok=True,parents=True)
    loader.OUT,loader.CACHE=OUT,CACHE
    return loader.Study(RAW)


def dev(s):
    original=s.get('development')[0]
    src=OLD/'development_expansion.json'
    assert sha(src)==read_json(OLD/'FROZEN.json')['bindings'][src.name]
    rows=read_json(src)['rows']
    return original,loader.assemble(s,rows,original,'development_extended')


def quick(data):
    return subset(data,previous.cohort_ids(data.cases))


def write(name,rows):
    keyed_table(OUT/(name+'.csv'),rows)
