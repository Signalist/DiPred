"""Prepare cadence-matched trajectory contrasts from the existing legal issues."""

from collections import defaultdict
from itertools import combinations

import numpy as np
import torch
from torch.nn import functional as F

from score_directions import IDS


FAMILY = ["role","domain","file","member","rate"]
WITHIN = np.array([[0,1],[2,3],[4,5],[6,7]])
CROSSED = np.array([[0,3],[2,1],[4,7],[6,5]])


def pairs(table):
    blocks = defaultdict(lambda: defaultdict(list))
    for (_,domain,file,_,rate),group in table.groupby(FAMILY,dropna=False,sort=True):
        key = group.index.to_numpy()
        origins = group.origin.to_numpy()
        a,b = np.triu_indices(len(key),1)
        use = np.abs(origins[a]-origins[b]) >= 20
        if use.any():
            blocks[domain,rate][file].append(np.stack((key[a[use]],key[b[use]]),1))
    return {k:{f:np.concatenate(groups) for f,groups in v.items()}
            for k,v in blocks.items() if len(v)>=2}


def schedule(table,steps,seed):
    rng = np.random.default_rng(seed+97)
    blocks = pairs(table)
    measured = sorted(d for d in blocks if d[0]=="source")
    other = sorted(d for d in blocks if d[0]!="source")
    assert measured and other

    def draw(groups):
        domain = groups[rng.integers(len(groups))]
        choices = blocks[domain]
        ids = rng.choice(sorted(choices),2,replace=False)
        return [choices[f][rng.integers(len(choices[f]))] for f in ids]

    return np.stack([np.concatenate((*draw(measured),*draw(other))) for _ in range(steps)])


def legal_pairs(table,mixed):
    """Validate the exact matched training contrast plan."""
    for step in mixed:
        assert len(set(step))==8
        selected = table.iloc[step].reset_index(drop=True)
        for role in (WITHIN,CROSSED):
            a,b = [selected.iloc[role[:,j]].reset_index(drop=True) for j in (0,1)]
            assert a.domain.eq(b.domain).all() and a.rate.eq(b.rate).all()
            assert a.file.eq(b.file).all() if role is WITHIN else a.file.ne(b.file).all()
            if role is WITHIN:
                assert a.member.eq(b.member).all() and (a.origin-b.origin).abs().ge(20).all()


@torch.no_grad()
def label(h,combo,q,y,scale):
    fixed = ((h-y).square().mean(1,keepdim=True))
    baseline = F.avg_pool3d(fixed,(1,8,8))
    competitors = F.avg_pool3d(torch.cat(((q-y).square().mean(1,keepdim=True),
                                         (combo-y).square().mean(1,keepdim=True)),dim=1),(1,8,8))
    return (baseline-competitors)/(baseline+competitors+scale**2)


def long_pairs(table, risk):
    """Give original-file comparison weights independent of its pair count."""
    result = []
    for (_,domain,file,member,rate),group in table.groupby(FAMILY,sort=True):
        identifiers = group.index.to_numpy()
        for a,b in combinations(identifiers,2):
            if abs(table.loc[a,"origin"]-table.loc[b,"origin"])<20:
                continue
            for i,target in enumerate(("native","ordinary")):
                result.append(dict(domain=domain,file=file,member=member,rate=rate,first=int(a),second=int(b),
                                   candidate=target,risk_a=float(risk[a,i]),risk_b=float(risk[b,i])))
    return result


def key_rows(table):
    return table[IDS].astype({"file":str}).to_dict("records")
