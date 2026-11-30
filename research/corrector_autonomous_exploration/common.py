"""Study identities, registered rapid cohort and authenticated forecast reuse."""
import csv
import json
import os
from collections import defaultdict
from time import perf_counter
from pathlib import Path

import numpy as np
import torch
from reliability.backbone import configure
from research.corrector.run import sha
from research.corrector_cross_window_spacetime import data as loader
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_spacetime_validation.outer import subset
from research.corrector_transfer_diagnosis.development import keyed_table
from research.corrector_window_study.data import RAW, read_json
from research.corrector_final_field.protocol import certify, ROOT, PRIOR, FEEDBACK

NAME = 'corrector_autonomous_exploration'
OUT, CACHE, FIG = (ROOT / d / NAME for d in ('results', '.cache', '.User'))
LAST = ROOT / 'results/corrector_final_field'
START = '2026-11-30T02:30:23+00:00'
BASE = '53c7bc9c3aa7b7b63d8963b36a7cff225c4683d3'


def groups(cases):
    ids = defaultdict(list)
    for i, c in enumerate(cases):
        ids[c['file']].append(i)
    return ids


def cohort_ids(cases):
    selected = []
    for ids in groups(cases).values():
        ordered = sorted(ids, key=lambda i: cases[i]['start'])
        selected.extend(ordered[j] for j in np.linspace(0, len(ordered)-1, 6).round().astype(int))
    assert len(set(selected)) == len(selected) == 72
    return selected


def register():
    for directory in (OUT, CACHE, FIG, OUT/'checkpoints'):
        directory.mkdir(parents=True, exist_ok=True)
    frozen, audit = certify(LAST)
    for name in ('development_expansion.json', 'later_plan.json', 'period_plan.json'):
        assert sha(LAST/name) == audit['files'][name]
        if not (OUT/name).exists():
            (OUT/name).write_bytes((LAST/name).read_bytes())
    rows = read_json(OUT/'development_expansion.json')['rows']
    plan = dict(start_utc=START, base=BASE, training=[822,46], development=[492,12],
                quick=[rows[i] for i in cohort_ids(rows)], prior_test_manifest_blob=frozen['prior_test_manifest_blob'],
                max_seconds=3600, stop_new_directions_seconds=2520, reserve_seconds=900,
                max_updates=24000, max_full=2, max_short=16, seed=42, steps=6000,
                reference='A-simple, additionally B and S3', target='50% physical MSE reduction vs A-simple',
                retain='★ 保留 for promising sub-target results; record evidence level and limitations',
                promotion='At 1000 steps prefer >0.3% over matched local, multiple tracks and time blocks; select at most two after mechanism checks. Freeze on full dev.',
                pressure='If full-dev gain vs A-simple >1% and time remaining before final 15 min permits, prioritize 8863 then 25482; no reference retraining.')
    if (OUT/'protocol.json').exists():
        assert read_json(OUT/'protocol.json') == plan
    else:
        atomic_json(OUT/'protocol.json',plan)
    return plan


def study():
    configure()
    loader.OUT, loader.CACHE = OUT, CACHE
    return loader.Study(RAW)


def reuse(bucket):
    dest = CACHE/bucket
    dest.mkdir(exist_ok=True)
    for p in (LAST.parent.parent/'.cache'/LAST.name/bucket).glob('*'):
        if p.suffix in ('.pt','.json') and not (dest/p.name).exists():
            os.link(p,dest/p.name)


def development(subject):
    old = subject.get('development')[0]
    reuse('native')
    rows = read_json(OUT/'development_expansion.json')['rows']
    return old, loader.assemble(subject,rows,old,'development_extended')


def read_csv(name):
    with name.open() as f:
        return list(csv.DictReader(f))


def save_csv(name, rows):
    keyed_table(OUT/name, rows)
