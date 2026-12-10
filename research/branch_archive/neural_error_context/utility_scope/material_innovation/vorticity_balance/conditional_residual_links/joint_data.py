"""Assemble matched residual-pair probes from the usual cached single issue."""

from fit_driven import evaluation_inputs, training_inputs

from dataclasses import dataclass
from pathlib import Path

import torch

from boundary_edges import Fold
from data_band import MatchedWindows
from episode_model import UNIT, coarse
from fit_age_probe import source_observation
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import OUT as EDGE
from fit_horizon_state import verify
from fit_pairs import AUX, auxiliary
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import HiddenArchive
from physical_fields import SCOPES
from score_components import checked

ROOT = Path(__file__).resolve().parent
LAGS = (1,4)
TILE = 2
ARMS = ("aligned","lead_mismatch","orthogonal_control")
TARGETS = ("residual","increment")
EPS = 1e-10


@dataclass
class Window:
    prior: object
    clean: torch.Tensor
    truth: torch.Tensor
    rows: object
    panel: object


class Windows:
    def __init__(self):
        self.bank = MatchedWindows()
        self.cache = HiddenArchive()
        self.baselines,self.hashes = reference_receipts()
        self.specs = tuple(verify(s) for s in (COVERAGE,BASIS,EXPERTS,AUX))
        self.roster = checked(EDGE/"42","roster.csv.gz").query('split=="source"')
        self.mix = weights()

    @torch.no_grad()
    def fold(self,index):
        local = Fold(index,self.bank.fold(index))
        packet,truth,draws,panels = batches(local,self.cache,index,*self.specs[:3])
        ref = FrozenReference(index,self.baselines)
        aux = auxiliary(index,self.specs[3])["forward"]
        prior,meta = training_inputs(local,index,self.cache,packet,truth,ref.replay(packet)[1],self.mix,aux)
        histories = source_observation(local,self.roster[self.roster.fold.eq(index)],meta)
        clean,_ = self.cache.lookup(histories)
        source = Window(prior,clean,truth,meta,None)
        held = []
        for panel,item,expert in panels:
            if panel.scope not in SCOPES:
                continue
            point = expert if panel.scope==SCOPES[0] else ref.replay(item)[1]
            pack,_,rows = evaluation_inputs(panel,item,index,point,self.mix,self.cache,aux)
            assert set(meta.input_sha256).isdisjoint(rows.input_sha256)
            clean,_ = self.cache.lookup(panel.data["x"])
            held.append(Window(pack,clean,panel.data["y"],rows,panel))
        return source,held,draws


def tiles(field):
    n,c,t,h,w = field.shape
    return (field.reshape(n,c,t,h//TILE,TILE,w//TILE,TILE)
            .permute(0,2,3,5,1,4,6).reshape(n,t,h//TILE,w//TILE,c*TILE**2))


def tile_mean(field):
    return tiles(field).reshape(len(field),field.shape[2],field.shape[3]//TILE,
                                field.shape[4]//TILE,field.shape[1],TILE**2).mean(-1)


def unit(value):
    return value/value.norm(dim=-1,keepdim=True).clamp_min(EPS)


def dot(a,b):
    return (a*b).sum(-1)


def revision_tiles(clean):
    n,stages,channels,t,h,w = clean.shape
    assert (stages,channels,t)==(4,2,20)
    revision = clean.diff(dim=1)
    shape = (n,3,t,h//TILE,w//TILE,channels*TILE**2)
    vec = tiles(revision.flatten(0,1)).reshape(shape).permute(0,2,3,4,1,5)
    increment = torch.cat((torch.zeros_like(vec[:,:1]),vec.diff(dim=1)),dim=1)
    return vec,increment


def pair_index(device):
    target = torch.cat([torch.arange(1+lag,20,device=device) for lag in LAGS])
    length = [19-lag for lag in LAGS]
    lag = torch.repeat_interleave(torch.tensor(LAGS,device=device),torch.tensor(length,device=device))
    earlier = target-lag
    displaced = torch.cat([torch.arange(v,device=device).roll(v//2)+start
                           for start,v in zip((0,length[0]),length)])
    assert (earlier>=1).all() and torch.equal(lag,lag[displaced])
    assert not (target==target[displaced]).any()
    return target,earlier,lag,displaced


def cross_gram(a,b):
    return (unit(a).unsqueeze(-2)*unit(b).unsqueeze(-3)).sum(-1).flatten(-2)


def rotate_leads(vec,permutation,signs):
    permute = permutation[None,:,None,None,None,:].expand_as(vec)
    return vec.gather(-1,permute)*signs[None,:,None,None,None,:]


def local_marginals(vec):
    gram = cross_gram(vec,vec)[...,[1,2,5]]
    return torch.cat(((vec.norm(dim=-1)/UNIT).asinh(),gram),dim=-1)


@torch.no_grad()
def descriptors(query,clean,observed_state):
    """All inputs are known from the observed window and one strong issue."""
    later,earlier,lag,displaced = pair_index(query.device)
    revisions = revision_tiles(clean)
    last = tiles(clean[:,-1])
    last_increment = last-torch.cat((last[:,:1],last[:,:-1]),dim=1)
    relational_terminal = [dot(unit(v[:,later]),unit(v[:,earlier]))[...,None] for v in (last,last_increment)]
    terminal_risk = [(v.norm(dim=-1,keepdim=True)/UNIT).asinh() for v in (last,last_increment)]
    per_lead = torch.cat((tile_mean(query),*terminal_risk,*[local_marginals(v) for v in revisions]),dim=-1)
    support = tile_mean(observed_state).mean(1,keepdim=True).expand(-1,len(later),-1,-1,-1)
    step = lag[None,:,None,None,None].to(query).expand_as(support[...,:1])/4
    common = torch.cat((per_lead[:,later],per_lead[:,earlier],*relational_terminal,support,step),dim=-1)
    correct = torch.cat([cross_gram(v[:,later],v[:,earlier]) for v in revisions],dim=-1)
    length = last.shape[-1]
    rng = torch.Generator(device="cpu").manual_seed(814299)
    permutation = torch.stack([torch.randperm(length,generator=rng) for _ in range(20)]).to(query.device)
    signs = (2*torch.randint(2,(20,length),generator=rng)-1).to(query)
    shuffled = [rotate_leads(v,permutation,signs) for v in revisions]
    for v,q in zip(revisions,shuffled):
        torch.testing.assert_close(local_marginals(v),local_marginals(q),atol=3e-6,rtol=1e-6)
    scrambled = torch.cat([cross_gram(v[:,later],v[:,earlier]) for v in shuffled],dim=-1)
    return common,dict(zip(ARMS,(correct,correct[:,displaced],scrambled)))


@dataclass
class PairTargets:
    cosine: torch.Tensor
    valid: torch.Tensor
    inner: torch.Tensor
    power: torch.Tensor


@torch.no_grad()
def labels(truth,anchor):
    error = coarse(truth-anchor)
    innovation = error-torch.cat((error[:,:,:1],error[:,:,:-1]),dim=2)
    later,earlier,_,_ = pair_index(error.device)
    e = torch.stack([tiles(v) for v in (error,innovation)],dim=-2)
    a,b = e[:,later],e[:,earlier]
    valid = (a.norm(dim=-1)>EPS)&(b.norm(dim=-1)>EPS)
    donor = unit(b)
    return PairTargets(dot(unit(a),donor),valid,dot(a,donor),a.square().sum(-1))
