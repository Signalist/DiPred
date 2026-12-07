"""Physical coordinates and across-original donor matching for the diagnostic."""
from dataclasses import dataclass

import torch

from episode_model import UNIT, coarse
from prepare_prefix_direction import common_observed
from regime_data import HISTORY
from stage_geometry import full

W = 2
SITES = 32
SHELLS = 4
WIDTH = 2
ARMS = ("past","activity","history","native","shifted")


def tile(field):
    n,c,t,h,w = field.shape
    assert h*w//W**2 == SITES
    return field.reshape(n,c,t,h//W,W,w//W,W).permute(3,5,0,1,2,4,6).reshape(SITES,n,c*t*W**2)


def untile(z):
    n = z.shape[1]
    low = z.reshape(4,8,n,2,20,W,W).permute(2,3,4,0,5,1,6).reshape(n,2,20,8,16)
    return full(low)


def power(a):
    return a.square().mean(dim=-1)


def rescale(a, goal):
    size = power(a).sqrt()
    return a * (goal / size.clamp_min(1e-9))[..., None]


def shared_future(field, rate):
    assert field.shape[2] == 20
    return torch.where(rate[:,None,None,None,None]==1,field[:,:,1::2],field[:,:,:10])


@dataclass
class View:
    rows: object
    past: torch.Tensor
    active: torch.Tensor
    history: torch.Tensor
    native: torch.Tensor
    error: torch.Tensor
    anchor: torch.Tensor

    def part(self, ids):
        return View(self.rows.iloc[ids].reset_index(drop=True),
                    *(getattr(self,k)[:,ids] for k in ("past","active","history","native","error")),
                    self.anchor[ids])


@torch.no_grad()
def view(panel, ids, anchor):
    x = panel.data["x"][ids]
    if not torch.is_tensor(x):
        raise TypeError("Expected physical observations.")
    refs = panel.data["refs"]
    meta = panel.data["rows"].iloc[ids].reset_index(drop=True)
    rate=x.new_tensor(meta.rate.to_numpy())
    past = coarse(common_observed(x,rate))
    speed = past[:,:,-1:]
    observation = tile((past/UNIT).asinh())
    activity = power(tile(past.diff(dim=2)/UNIT)).sqrt().asinh().unsqueeze(-1)
    history, native = [tile(((coarse(shared_future(refs[key][ids],rate))-speed)/UNIT).asinh())
                       for key in (HISTORY,"native")]
    e = tile(coarse(panel.data["y"][ids]-anchor))
    return View(meta,observation,activity,history,native,e,anchor)


def shifted(x):
    return x.unflatten(0,(4,8)).roll(2,1).flatten(0,1)


def metric(query, bank, spread):
    result = torch.cdist(query/spread,bank/spread).square() / bank.shape[-1]
    return result


def unique_history_pairs(distance, meta):
    grouped = list(meta.groupby("file",sort=True).indices.values())
    best, chosen = [], []
    for g in grouped:
        values, indices = distance[..., g].min(dim=-1)
        best.append(values)
        chosen.append(torch.as_tensor(g,device=distance.device)[indices])
    values = torch.stack(best,dim=-1)
    take = torch.stack(chosen,dim=-1)
    d, k = values.topk(SHELLS*WIDTH,dim=-1,largest=False)
    assert d.isfinite().all(), "Each query needs eight eligible distinct source originals."
    return d, take.gather(-1,k)


def retrieval(bank, query):
    """Use only issued/observed fields and eligibility before gathering donor errors."""
    sd_p = bank.past.std(1,keepdim=True,unbiased=False).clamp_min(.12)
    sd_a = bank.active.std(1,keepdim=True,unbiased=False).clamp_min(.08)
    activity = metric(query.active,bank.active,sd_a)
    history = metric(query.past,bank.past,sd_p)+.25*activity
    eligible = (query.rows.group.to_numpy()[:,None]!=bank.rows.group.to_numpy()[None,:])
    eligible &= (query.rows.rate.to_numpy()[:,None]==bank.rows.rate.to_numpy()[None,:])
    eligible &= (query.rows.file.to_numpy()[:,None]!=bank.rows.file.to_numpy()[None,:])
    history = history.masked_fill(~torch.as_tensor(eligible,device=history.device),torch.inf)
    d,pool = unique_history_pairs(history,bank.rows)
    spread = torch.cat((bank.history,bank.native),dim=1).std(1,keepdim=True,unbiased=False).clamp_min(.12)
    issued = {
        "past":history, "activity":activity,
        "history":metric(query.history,bank.history,spread),
        "native":metric(query.native,bank.native,spread),
        "shifted":metric(shifted(query.native),shifted(bank.native),shifted(spread)),
    }
    pairs, chosen, end = {},{},{}
    block=torch.arange(SITES,device=pool.device)[:,None,None]
    for key, rank in issued.items():
        score=rank.gather(-1,pool).unflatten(-1,(SHELLS,WIDTH))
        pick=score.argmin(-1,keepdim=True)
        selected=pool.unflatten(-1,(SHELLS,WIDTH)).gather(-1,pick).squeeze(-1)
        donor=bank.error[block,selected]
        pairs[key]=donor.mean(dim=-2)
        chosen[key]=selected
        end[key]=(history.gather(-1,selected),power(pairs[key])/power(donor).mean(-1).clamp_min(1e-9))
    return pairs, chosen, end, bank.error[block,pool]


def fitted_gain(q, action):
    weights=q.anchor.new_tensor(1/q.rows.file.map(q.rows.file.value_counts()).to_numpy())[None,:,None]
    gains = {}
    for rate in (1,2):
        keep=q.rows.rate.to_numpy()==rate
        x=action[:,keep]
        y=q.error[:,keep]
        w=weights[:,keep]
        gains[rate]=(x*y*w).sum().div((x.square()*w).sum().clamp_min(1e-8)).clamp(0.,1.)
    return gains


def scale(q, action, gains):
    a=action.new_tensor([gains[r].item() for r in q.rows.rate])
    return action*a[None,:,None]


def equality(actions):
    goal = power(actions["history"]).sqrt()
    valid=torch.stack([power(x)>1e-15 for x in actions.values()]).all(0)
    return {k:rescale(a,goal*valid) for k,a in actions.items()}
