"""Learn a free velocity increment conditioned on train-coverage sensitivity."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire_poitiers import sha_file, write
from coverage_directions import ROOT_OUT as DIRECTION_FITS, REPLACEMENTS, blocks, checked_model, coverage_splits
from episode_data import Support
from fit_excitation_coverage import OUT as COVERAGE, STEPS
from fit_fixed_coverage_state import OUT as STATE, build_cases
from fit_operator import predict, restore
from fit_signed_state import inputs, readouts, schedule
from local_context_operator import CUTS
from probe_repeatability import PANEL_NAMES, ROOT, load_panels, select
from regime_data import CENTER, SCALE
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_external import GZIP


OUT = ROOT / "neural"
ARMS = ("exposure_signed", "exposure_power", "seed_signed", "power_only_direction")
SPACE = (1,4,4)


def pool(x):
    return F.avg_pool3d(x,SPACE)


@torch.no_grad()
def observation(history):
    helper = Support()
    segments = []
    for cut in CUTS:
        prefix = history[:,:, :cut]
        prediction = torch.cat([helper.forecasts(z.contiguous())[0] for z in prefix.split(8)])
        error = history[:,:,cut:cut+4] - prediction
        local = (pool(error)/SCALE).asinh()
        magnitude = (pool(error.square()).sqrt()/SCALE).asinh()
        motion = (pool(prediction.diff(dim=2,prepend=prefix[:,:,-1:]))/SCALE).asinh()
        segments.append(torch.cat((local,magnitude,motion),dim=1))
    observed = torch.stack(segments,dim=1)
    assert observed.shape[1:4] == (3,6,4)
    return observed


def tensors(panel,a,n,r,cues,mode):
    x,h,b,c = (panel[k] for k in ("x","h","b","c"))
    d, alternate,_ = blocks(panel,a,n,r)
    act = alternate["initialization"] if mode=="seed_signed" else alternate["excitation"]
    last = x[:,:,-1:]
    drift = (last-x[:,:,-5:-4]).expand_as(c)
    field = torch.cat((c-last,b-c,h-c,d,c.diff(dim=2,prepend=last),drift),dim=1)
    lead = torch.arange(1,21,device=c.device,dtype=c.dtype).view(1,1,20,1,1).expand_as(c[:,:1]) / 20
    rate = torch.as_tensor(panel["rows"].rate.to_numpy(),device=c.device,dtype=c.dtype).view(-1,1,1,1,1).expand_as(lead)
    active = (pool(act)/SCALE).asinh()
    energy = (pool(act.square()).sqrt()/SCALE).asinh()
    if mode=="power_only_direction":
        active = torch.zeros_like(active)
    direction = torch.cat((active,energy),dim=1)
    field = torch.cat(((pool(field)/SCALE).asinh(),pool(lead),pool(rate),direction),dim=1)
    raw = cues.clone()
    if mode=="exposure_power":
        raw[:,:,:2] = 0
    return field,raw


class ExposureNet(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.query = nn.Sequential(nn.Conv3d(channels,20,3,padding=1),nn.SiLU(),nn.Conv3d(20,20,1))
        self.history = nn.Sequential(nn.Conv3d(6,16,3,padding=1),nn.SiLU(),nn.Conv3d(16,20,1))
        self.key = nn.Conv3d(20,8,1)
        self.value = nn.Conv3d(20,12,1)
        self.query_key = nn.Conv3d(20,8,1)
        self.time_pos = nn.Parameter(torch.zeros(1,len(CUTS)*4,8,1,1))
        self.decode = nn.Sequential(nn.Conv3d(32,16,3,padding=1),nn.SiLU(),nn.Conv3d(16,2,1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self, field, support):
        q = self.query(field)
        window_count, cuts = support.shape[:2]
        z = self.history(support.flatten(0,1))
        def tokens(x):
            return x.unflatten(0,(window_count,cuts)).permute(0,1,3,2,4,5).flatten(1,2)
        key = tokens(self.key(z)) + self.time_pos
        value = tokens(self.value(z))
        query = self.query_key(q)
        weights = (torch.einsum("ncthw,nkchw->ntkhw",query,key) / (8**.5)).softmax(dim=2)
        state = torch.einsum("ntkhw,nkchw->ncthw",weights,value)
        out = self.decode(torch.cat((q,state),dim=1))
        return F.interpolate(out,size=(20,32,64),mode="trilinear",align_corners=True)*SCALE,state


@torch.no_grad()
def restore_crossfit(folder, source, target, checks, fold):
    group = build_cases((target,))
    codes = target["rows"].group.map(group).to_numpy()
    out = torch.empty_like(target["c"])
    for i in (0,1):
        note = folder/f"inner{i}"
        assert sha_file(note/"receipt.json") == checks[note.name]
        j = np.flatnonzero(codes!=i).tolist()
        assert set(source["rows"].group)==set(target["rows"].group)
        now = restore(note,STEPS[-1],False)
        out[j] = predict(now,target,j,"solve_blank").cuda()
    return out


def from_previous(train,fold,seed):
    (narrow,narrow_fit),(broad,broad_fit) = train
    config_dir = DIRECTION_FITS / str(seed)
    proof = read_json(config_dir/"receipt.json")
    result=[]
    if seed==42:
        cross_dir = STATE / str(seed)
        previous = read_json(cross_dir/"receipt.json")["inner"]
        bound = {f"inner{i}":previous[f"{fold}/crossfit/inner{i}"] for i in (0,1)}
        result.append(restore_crossfit(cross_dir/str(fold)/"crossfit",broad_fit,broad_fit,bound,fold))
    else:
        bound = {f"inner{i}":proof["fits"][f"{fold}/broad/inner{i}"] for i in (0,1)}
        result.append(restore_crossfit(config_dir/str(fold)/"broad",broad_fit,broad_fit,bound,fold))
    for family, source in (("narrow",narrow_fit),("alternate",broad_fit)):
        bound = {f"inner{i}":proof["fits"][f"{fold}/{family}/inner{i}"] for i in (0,1)}
        result.append(restore_crossfit(config_dir/str(fold)/family,source,broad_fit,bound,fold))
    return broad,tuple(result)


def train_new(x,c,y,draws,path,seed,stamp):
    path.mkdir(parents=True,exist_ok=True)
    note = path/"receipt.json"
    if note.is_file():
        checked = read_json(note)
        assert checked["definition"]==stamp and read_json(path/"draws.json")==draws
        assert all(sha_file(path/k)==v for k,v in checked["products"].items())
        return
    torch.manual_seed(seed)
    net = ExposureNet(x[0].shape[1]).cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.00025,weight_decay=.001)
    logs = []
    for step,idx in enumerate(draws,1):
        correction,state = net(*(f[idx] for f in x))
        forecast = c[idx]+correction
        if step==1:
            assert torch.equal(forecast,c[idx])
        mse = ((forecast-y[idx])/SCALE).square()
        opt.zero_grad(set_to_none=True)
        mse.mean().backward()
        grad = nn.utils.clip_grad_norm_(net.parameters(),.25)
        support_grad = net.history[0].weight.grad.norm()
        if step==2:
            assert support_grad.item()>0.
        opt.step()
        values = [mse.mean(),mse[:,:,0].mean(),mse[:,:,:5].mean(),mse[:,:,-5:].mean(),correction.square().mean(),
                  state.var(unbiased=False),grad,support_grad]
        logs.append([step,*torch.stack(values).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(net.state_dict(),path/f"step{step}.pt")
    table = pd.DataFrame(logs,columns=["step","mse","first","early5","late5","increment_energy","state_variance","gradient","support_gradient"])
    assert np.isfinite(table.to_numpy()).all()
    table.to_csv(path/"train.csv",index=False)
    write(path/"draws.json",draws)
    write(note,dict(definition=stamp,updates=len(draws),parameters=sum(p.numel() for p in net.parameters()),
                    products={p.name:sha_file(p) for p in path.iterdir() if p!=note}))


def reader(place, channels, step):
    f = place / f"step{step}.pt"
    assert sha_file(f) == read_json(place/"receipt.json")["products"][f.name]
    net = ExposureNet(channels).cuda().eval()
    net.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    return net


def main(seed):
    panels,encoded,identity = load_panels()
    dest = OUT/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    stamp = dict(protocol=sha_file(ROOT/"CONDITIONAL_PROTOCOL.md"), code=sha_file(__file__), data=identity,
                 directions=sha_file(DIRECTION_FITS/str(seed)/"receipt.json"), seed=seed,
                 fold_groups=[list(x) for x in FOLDS], steps=list(STEPS), arms=list(ARMS))
    lock=dest/"definition.json"
    if lock.is_file():
        assert read_json(lock)==stamp
    else:
        write(lock,stamp)
    hash_=sha_file(lock)
    all_rows, fits = [],{}
    for fold,held in enumerate(FOLDS):
        train = coverage_splits(panels,encoded,held)
        broad, converted = from_previous(train,fold,seed)
        cues = observation(broad["x"])
        order = schedule(broad,list(range(len(broad["rows"]))),seed+fold)
        a_model,n_model,r_model = (checked_model(owner,fold,pool_) for owner,pool_ in (
            (seed,"broad"),(seed,"narrow"),(REPLACEMENTS[seed],"broad")))
        cases = []
        for scope,p,fields in zip(PANEL_NAMES,panels,encoded):
            _,j = fold_arrays(p["rows"].to_dict("records"),held)
            meta = inputs(p,j)
            q = select(p,j)
            assert not set(broad["rows"].actual_file)&set(q["rows"].file)
            a,n,r = (predict(net,fields,j,"solve_blank").cuda() for net in (a_model,n_model,r_model))
            support = observation(q["x"])
            cases.append((scope,meta,q,a,n,r,support))
            refs = dict(p["refs"],frozen_broad_field=None)
            for name,out in refs.items():
                fields_ = a if out is None else out[j]
                all_rows.extend(dict(z,scope=scope) for z in readouts(meta,fields_,name,0,seed,"numerical",fold))
        for mode in ARMS:
            q = tensors(broad,*converted,cues,mode)
            folder=dest/str(fold)/mode
            train_new(q,broad["c"],broad["y"],order,folder,seed,hash_)
            fits[f"{fold}/{mode}"] = sha_file(folder/"receipt.json")
            for step in STEPS:
                model=reader(folder,q[0].shape[1],step)
                for scope,meta,p,a,n,r,support in cases:
                    query = tensors(p,a,n,r,support,mode)
                    with torch.inference_mode():
                        values = []
                        for raw in zip(*(x.split(8) for x in query),p["c"].split(8)):
                            d,_ = model(*raw[:2])
                            values.append(raw[-1]+d)
                        result = torch.cat(values)
                    all_rows.extend(dict(z,scope=scope) for z in readouts(meta,result,mode,step,seed,"numerical",fold))
            print(f"{seed} fold {fold} {mode} complete",flush=True)
    p = pd.DataFrame(all_rows)
    k = ["scope","file","boundary","rate","arm","checkpoint"]
    assert not p.duplicated(k+["lead"]).any() and p.groupby(k).lead.nunique().eq(20).all()
    p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16))
             ).to_csv(dest/"physical_leads.csv.gz",index=False,compression=GZIP)
    write(dest/"receipt.json",dict(definition=hash_,fits=fits,new_native_denoises=0,new_confirmation_opened=0,
                                   updates=len(fits)*STEPS[-1],
                                   products={f.name:sha_file(f) for f in dest.iterdir() if f.is_file() and f.name!="receipt.json"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    main(parser.parse_args().seed)
