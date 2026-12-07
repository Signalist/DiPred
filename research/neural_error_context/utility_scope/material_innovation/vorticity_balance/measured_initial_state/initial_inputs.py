"""Bind the current measured panels, admitted time coverage, and legal histories."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from build_direct_oof import data_source,fold_data
from episode_data import Support
from fit_measured_scope import combine,design,part
from fit_middle_coverage import match_orders
from fit_signed_state import schedule
from issue_middle_source import ANCHORS,ISSUE,TARGET,checked
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from verify_middle_content import CONTENT

ROOT = Path(__file__).resolve().parent
KEYS = ["file","group","boundary","rate"]
SEED = 42


def sources():
    confirmed = read_json(CONTENT)
    assert confirmed["unique_vector_frames"]==3600 and confirmed["targets"]==sha_file(TARGET)
    assert confirmed["anchors"]==sha_file(ANCHORS) and confirmed["issue"]==sha_file(ISSUE)
    labels,anchors,seen = (checked(x) for x in (TARGET,ANCHORS,ISSUE))
    assert labels["rows"]==anchors["rows"]==seen["rows"]
    panels,groups,evidence = data_source()
    full = dict(x=seen["x"],y=labels["y"],refs=seen["refs"],rows=pd.DataFrame(seen["rows"]))
    design(full,anchors["anchors"],Support())
    evidence = dict(archive=evidence,middle=sha_file(CONTENT))
    return panels,groups,full,evidence


def fold(panels,held,middle,site):
    original,test,legal,ids,scope = fold_data(panels,held,site)
    source_ids,_ = fold_arrays(middle["rows"].to_dict("records"),held)
    addition = part(middle,source_ids,site if site<len(FOLDS) else 0)
    both = combine(original,addition)
    assert set(held).isdisjoint(both["rows"].group) and set(legal["rows"].file).isdisjoint(both["rows"].file)
    return original,addition,both,test,legal,ids,scope


def inner_draws(original,addition,site,allowed):
    repository = match_orders(original,addition,site)
    transfer = {}
    for before,after in zip(repository["endpoint"],repository["middle"]):
        transfer.update(zip(before,after))
    assert len(transfer)==len(original["rows"])
    order = schedule(original,allowed,SEED+site)
    random = np.random.default_rng(41935+site)
    result = []
    for batch in order:
        step = []
        for a,b in zip(batch[::2],batch[1::2]):
            step.extend((transfer[a],transfer[b]) if random.integers(2) else (a,b))
        result.append(step)
    return result


def fields(parts):
    seen = {}
    for p in parts:
        for r,x in zip(p["rows"].itertuples(index=False),p["x"]):
            key = (r.file,r.boundary,r.rate)
            assert key not in seen
            seen[key] = x
    return seen


def observed(part,archive):
    return torch.stack([archive[r.file,r.boundary,r.rate] for r in part["rows"].itertuples(index=False)]).cuda()
