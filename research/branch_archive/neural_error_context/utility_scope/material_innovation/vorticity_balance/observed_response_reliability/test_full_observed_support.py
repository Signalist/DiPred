"""Test the legal past samples excluded by the common-clock representation."""
import argparse
from dataclasses import dataclass, replace

import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from episode_model import UNIT, coarse
from fit_episode import FITS, strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_response_reliability import ROOT, STEPS, assemble, predict, restore, train
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from prepare_prefix_direction import common_observed
from response_reliability import local_response
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

CUTS = (4, 6, 8)
ARMS = ("common_only", "all_observed")


def indices(length, device):
    return torch.linspace(0, length - 1, 4, device=device).round().long()


@dataclass
class Material:
    shared: torch.Tensor
    all_observed: torch.Tensor
    last: torch.Tensor
    observed: torch.Tensor

    def view(self, row, arm):
        values = self.shared if arm == "common_only" else self.all_observed
        return values[row], self.last[row]


@torch.no_grad()
def material(x, rate):
    core = coarse(common_observed(x, rate))
    full = coarse(x)
    fields, extras, guesses, truth = [], [], [], []
    near = rate == 1
    for end in CUTS:
        start = core[:, :, :end]
        now = torch.where(near, 2*end-1, end+9).long()
        common_id = indices(end, x.device)
        old_id = indices(10, x.device)
        fast_id = 2*common_id
        broader = torch.where(near[:, None, None, None, None], full[:, :, fast_id], full[:, :, old_id])
        xage = torch.where(near[:, None], fast_id[None, :], old_id[None, :])
        cage = torch.where(near[:, None], (2*common_id+1)[None, :], (common_id+10)[None, :])
        assert (xage <= now[:, None]).all() and (cage <= now[:, None]).all()
        assert (xage < now[:, None]).all()
        recent = (start[:, :, -4:]/UNIT).asinh().flatten(1,2)
        h, w = recent.shape[-2:]
        for sources, sample, ages in ((fields,start[:, :, common_id],cage), (extras,broader,xage)):
            elapsed = (ages-now[:, None]).to(x) * (rate[:, None]*.02) / .4
            clock = elapsed[:, :, None, None].expand(-1,-1,h,w)
            sources.append(torch.cat((recent,(sample/UNIT).asinh().flatten(1,2),clock),dim=1))
        guesses.append(start[:, :, -1])
        truth.append(core[:, :, end:end+2])
    return Material(torch.stack(fields,2), torch.stack(extras,2), torch.stack(guesses,2), torch.cat(truth,2))


class PrefixComparison(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv3d(20,24,(1,3,3),padding=(0,1,1)),nn.SiLU(),
                                 nn.Conv3d(24,14,(1,3,3),padding=(0,1,1)),nn.SiLU(),
                                 nn.Conv3d(14,4,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, prefix, last):
        raw = self.net(prefix).unflatten(1,(2,2)).transpose(2,3)
        return (last.unsqueeze(3)+UNIT*raw).flatten(2,3)


def fit_proxy(path, data, arm, order, identity, smoke):
    weights = path / "prefix.pt"
    torch.manual_seed(42)
    model = PrefixComparison().cuda()
    if not smoke and (path/"receipt.json").exists():
        r = verify(path)
        assert r["definition"] == identity and r["products"][weights.name] == sha_file(weights)
        model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
        return model.eval()
    trace = []
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    for k, row in enumerate(order,1):
        opt.zero_grad(set_to_none=True)
        pred = model(*data.view(row,arm))
        diff = (pred-data.observed[row]).square()
        (diff.mean()/UNIT**2).backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(),1.)
        if k == 1:
            assert torch.equal(pred, data.last[row].repeat_interleave(2,dim=2))
        if k == 2:
            assert model.net[0].weight.grad.norm() > 0
        opt.step()
        trace.append((k,diff.mean().item(),norm.item()))
    if not smoke:
        path.mkdir(exist_ok=True,parents=True)
        torch.save(model.state_dict(),weights)
        pd.DataFrame(trace,columns=("step","observed_target_mse","gradient")).to_csv(path/"train.csv",index=False)
        save_receipt(path,"receipt.json",definition=identity,updates=len(order),parameters=sum(p.numel() for p in model.parameters()),
                     new_native_denoises=0,new_confirmation_opened=0)
    return model.eval()


@torch.no_grad()
def change_error(current, x, proxy, mode):
    delta = x.observed-proxy(*x.view(slice(None),mode))
    error, forecast, base = local_response(delta/UNIT)
    return replace(current,error=error,predicted=forecast,base=base),delta


def held_risks(p, data, delta, mode, fold):
    now = data.observed-data.last.repeat_interleave(2,dim=2)
    metrics = torch.stack((now.square().mean((1,3,4)),delta.square().mean((1,3,4))),dim=-1)
    info = p.data["rows"][["file","group","boundary","rate"]].to_dict("records")
    return [dict(**m,scope=p.scope,fold=fold,arm=mode,cut=CUTS[t//2],lead=t%2+1,persist=v[0],mse=v[1])
            for m,window in zip(info,metrics.tolist()) for t,v in enumerate(window)]


def run(smoke):
    bank, archive = MatchedWindows(), HiddenArchive()
    out = ROOT / "complementary_observations"
    identity = out / "definition.json"
    baseline = FITS / "measured_prefix_42_480"
    recipe = dict(code={k:sha_file(ROOT/k) for k in ("test_full_observed_support.py",
                                                     "FULL_OBSERVATION.md","fit_response_reliability.py",
                                                     "response_reliability.py")},
                  source=bank.provenance,native=sha_file(RECORD/"receipt.json"),
                  upstream=sha_file(baseline/"receipt.json"),arms=list(ARMS))
    if not smoke:
        out.mkdir(exist_ok=True,parents=True)
        if not identity.exists():
            write(identity,recipe)
        assert read_json(identity)==recipe
    raw, observed, utility, fits = [],[],[],{}
    for fold in range(len(FOLDS)):
        a, _, panels, matches, _, clip, *_ = bank.fold(fold)
        ids = matched_ids(matches,len(a.data["rows"]))["measured"]
        anchor, proxy = strategy("measured",fold,42,clip)
        source = assemble(a,ids,archive,anchor,proxy)
        x = material(a.data["x"][ids],a.data["x"].new_tensor(a.data["rows"].iloc[ids].rate.to_numpy()))
        y = a.data["y"][ids]
        order = read_json(baseline/str(fold)/"direct_moment"/"order.json")
        if smoke:
            for arm in ARMS:
                early = fit_proxy(out,x,arm,order[:4],None,True)
                d,_ = change_error(source,x,early,arm)
                train(out,d,y,order[:4],[],"response_parallel",42,None,True)
            altered = a.data["x"][ids].clone()
            # These observations are later than the first cutoff at both rates.
            altered[:,:,14:] += .2
            alt = material(altered,altered.new_tensor(a.data["rows"].iloc[ids].rate.to_numpy()))
            torch.testing.assert_close(x.shared[:,:,0],alt.shared[:,:,0],atol=0,rtol=0)
            torch.testing.assert_close(x.all_observed[:,:,0],alt.all_observed[:,:,0],atol=0,rtol=0)
            print("True-cutoff legality, exact initialization and connected correction gradients.",flush=True)
            return
        seen = set(tensor_keys(a.data["x"][ids]))
        held = []
        for p in panels:
            xh = p.data["x"]
            assert seen.isdisjoint(tensor_keys(xh))
            z = assemble(p,slice(None),archive,anchor,proxy)
            t = material(xh,xh.new_tensor(p.data["rows"].rate.to_numpy()))
            held.append((p,z,t))
            records(raw,p,fold,"response_anchor",0,42,z.anchor.cpu())
        for arm in ARMS:
            parent = out / str(fold) / arm
            local = fit_proxy(parent/"proxy",x,arm,order,sha_file(identity),False)
            a0,_ = change_error(source,x,local,arm)
            validation = []
            for p,d,m in held:
                trial,delta = change_error(d,m,local,arm)
                validation.append((p,trial))
                observed.extend(held_risks(p,m,delta,arm,fold))
            location = parent/"corrector"
            train(location,a0,y,order,validation,"response_parallel",42,sha_file(identity),False)
            for piece in ("proxy","corrector"):
                fits[f"{fold}/{arm}/{piece}"] = sha_file(parent/piece/"receipt.json")
            for step in STEPS:
                net = restore(location,step)
                for p,d in validation:
                    delta = predict(net,d,"response_parallel")[0]
                    point = d.anchor.cpu() + delta
                    records(raw,p,fold,arm,step,42,point)
                    signed_rows(utility,p,arm,"measured",fold,42,step,point,delta)
            print("Identical common targets, changed legal past",fold,arm,flush=True)
    values = with_columns(pd.DataFrame(raw))
    key = ["scope","file","boundary","rate","arm","checkpoint","seed"]
    assert not values.duplicated(key+["lead"]).any() and values.groupby(key).lead.nunique().eq(20).all()
    values.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(observed).to_csv(out/"past_target_risks.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",definition=sha_file(identity),fits=fits,updates=len(fits)*STEPS[-1],
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    a = parser.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(a.smoke)
