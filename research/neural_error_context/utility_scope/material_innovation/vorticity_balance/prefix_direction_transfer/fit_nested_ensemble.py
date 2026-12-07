"""Learn a shared medium ensemble from fully nested terminal candidate features."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from fit_direction_readout import MEDIA, ROOT, sources
from fit_hidden import load, prediction, signed_rows
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids, ordered_draws
from observed_response import coarse, live_fields, rotate, support_fields
from prepare_nested_terminal import OUT as NESTED, UPDATES, groups, restore_scales
from prepare_prefix_direction import BANK, read_prefix, terminal_inputs
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUT = ROOT/"ensemble"
ARMS = ("ensemble_signed","ensemble_raw","ensemble_mismatched","ensemble_no_hidden","ensemble_free")
STEPS = (240,480,960)
WATCH = (120,240,480,720,960)


@dataclass
class EnsembleBatch:
    point: torch.Tensor
    common: torch.Tensor
    vectors: torch.Tensor
    support: dict

    def __len__(self):
        return len(self.point)

    def select(self, ids, arm):
        return self.common[ids], self.vectors[ids], self.support[arm][ids]


@torch.no_grad()
def freeze_experts(panel, archive, candidates, indices=None):
    output = []
    for model,scale in candidates:
        full,_,dependent = prediction(model,terminal_inputs(panel,archive,scale,indices),"hidden_aligned")
        output.extend(((full-dependent).to(panel.direct),dependent.to(panel.direct)))
    return torch.stack(output,dim=1)


@torch.no_grad()
def cues(panel, proxy, v, ids=None):
    part = slice(None) if ids is None else ids
    x = panel.data["x"][part]
    b = panel.data["refs"]["native"][part]
    p = panel.base()[part]
    rate = x.new_tensor(panel.data["rows"].rate.to_numpy())[part]
    zero = torch.zeros_like(p)
    q = live_fields(x,rate,p,b,zero,zero)
    # The four zero placeholders are replaced by expert inputs inside the model.
    q = torch.cat((q[:,:4],q[:,8:]),dim=1)
    support,_ = support_fields(proxy,x,rate)
    kinds = ("signed","raw","mismatched","raw","signed")
    return EnsembleBatch(p,q,v,{k:support[f"response_{u}"] for k,u in zip(ARMS,kinds)})


def compose(first, second):
    return EnsembleBatch(torch.cat((first.point,second.point)),torch.cat((first.common,second.common)),
                         torch.cat((first.vectors,second.vectors)),
                         {k:torch.cat((first.support[k],second.support[k])) for k in ARMS})


class Ensemble(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.Conv3d(18,16,3,padding=1),nn.SiLU(),
                                   nn.Conv3d(16,16,(3,1,1),padding=(3,0,0),dilation=(3,1,1)),nn.SiLU())
        self.observed = nn.Sequential(nn.Conv3d(10,16,(1,3,3),padding=(0,1,1)),nn.SiLU(),nn.Conv3d(16,20,1))
        self.attention = nn.Conv3d(16,4,1)
        self.out = nn.Sequential(nn.Conv3d(32,16,1),nn.SiLU(),nn.Conv3d(16,6,1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, fields, vectors, support, arm):
        if arm=="ensemble_no_hidden":
            meas,_,num,_ = vectors.unbind(dim=1)
            vectors = torch.stack((meas,rotate(meas),num,rotate(num)),dim=1)
        sig = (coarse(vectors.flatten(1,2))/.10).asinh()
        context = self.query(torch.cat((fields,sig),dim=1))
        key,state = self.observed(support).split((4,16),dim=1)
        weights = torch.einsum("ncthw,ncshw->ntshw",self.attention(context),key)*.5
        retrieve = torch.einsum("ntshw,ncshw->ncthw",weights.softmax(2),state)
        coeff = self.out(torch.cat((context,retrieve),dim=1))
        scale = 2*F.interpolate(coeff,size=(20,32,64),mode="trilinear",align_corners=False).tanh()
        if arm=="ensemble_free":
            a,b = scale[:,:2],scale[:,2:4]
            s = torch.cat((scale[:,4:5],scale[:,5:6]),dim=1)
            tail = (a+b+s)*.05
        else:
            tail = torch.einsum("nsthw,nscthw->ncthw",scale[:,:4],vectors) + .10*scale[:,4:]
        # The same frozen first frame is used by the entire comparison.
        return F.pad(tail[:,:,1:],(0,0,0,0,1,0)),retrieve,scale


@torch.inference_mode()
def infer(model,x,arm):
    return torch.cat([model(*x.select(ids,arm),arm)[0] for ids in torch.arange(len(x)).split(8)])


def train_case(path,x,y,order,held,seed,arm,definition,smoke):
    if not smoke and (path/"receipt.json").exists():
        assert verify(path)["definition"]==definition and read_json(path/"order.json")==order
        return
    torch.manual_seed(seed)
    model = Ensemble().cuda()
    optim = torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    start = perf_counter()
    log,valid = [],[]
    for step,ids in enumerate(order,1):
        delta,state,coefficients = model(*x.select(ids,arm),arm)
        result = x.point[ids]+delta
        loss = (result-y[ids]).square()
        optim.zero_grad(set_to_none=True)
        (loss.mean()/.01).backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(),.8)
        enc = model.observed[0].weight.grad.norm()
        g = model.query[0].weight.grad.norm()
        dec = model.out[-1].weight.grad.norm()
        if step==1:
            assert torch.equal(result,x.point[ids]) and dec>0 and state.var()>0
        if step==2:
            assert enc>0 and g>0
        optim.step()
        scalars = (loss.mean(),loss[:,:,:1].mean(),loss[:,:,:5].mean(),loss[:,:,-5:].mean(),delta.square().mean(),
                   state.var(),coefficients.square().mean(),norm,enc,g,dec)
        log.append([step,*torch.stack(scalars).detach().cpu().tolist()])
        if not smoke and step in STEPS:
            torch.save(model.state_dict(),path/f"step{step}.pt")
        if not smoke and step in WATCH:
            for panel,inputs in held:
                risks=(inputs.point+infer(model,inputs,arm)-panel.data["y"]).square().mean((1,3,4)).cpu().numpy()
                z=pd.DataFrame(risks).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                valid.append([step,panel.scope,z.mean(),z.iloc[0],z.iloc[:5].mean(),z.iloc[-5:].mean()])
    assert np.isfinite(log).all()
    if not smoke:
        names=["step","mse","first","early5","late5","energy","state_variance","coefficient_energy",
               "gradient","support_gradient","query_gradient","output_gradient"]
        pd.DataFrame(log,columns=names).to_csv(path/"train.csv",index=False)
        pd.DataFrame(valid,columns=["step","scope","mse","first","early5","late5"]).to_csv(path/"validation.csv",index=False)
        write(path/"order.json",order)
        save_receipt(path,"receipt.json",definition=definition,updates=len(order),
                     params=sum(p.numel() for p in model.parameters()),elapsed_s=perf_counter()-start,
                     new_native_denoises=0,new_confirmation_opened=0)


def net_at(path,step):
    file = path/f"step{step}.pt"
    assert read_json(path/"receipt.json")["products"][file.name]==sha_file(file)
    model = Ensemble().cuda().eval()
    model.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
    return model


@torch.no_grad()
def nested_bank(registry, folds, panels, partitions, indices, archive):
    outputs, membership = [], []
    for medium,p,used in zip(MEDIA,panels,indices):
        buffer = p.direct.new_empty((len(used),4,*p.direct.shape[1:]))
        marks = torch.zeros(len(used),dtype=torch.bool)
        saved = p.data["rows"].iloc[used].reset_index(drop=True)
        for trained in range(2):
            re = partitions[1-trained]
            loc = np.flatnonzero(saved.group.isin(re)).tolist()
            assert loc and not marks[loc].any()
            source = NESTED/str(registry)/str(folds)/str(trained)
            roster = read_json(source.parent/"receipt.json")["models"][str(trained)]
            candidates = []
            for role in MEDIA:
                path = source/role
                assert sha_file(path/"receipt.json")==roster[role]
                definition = read_json(path/"definition.json")
                specific = [used[j] for j in loc]
                assert set(tensor_keys(p.data["x"][specific])).isdisjoint(definition["fit_samples"])
                assert set(saved.iloc[loc].group).isdisjoint(definition["fit_groups"])
                assert sha_file(path/"state/receipt.json")==read_json(path/"receipt.json")["state"]
                candidates.append((load(path/"state",UPDATES),restore_scales(path)))
            buffer[loc] = freeze_experts(p,archive,candidates,specific)
            marks[loc] = True
            membership.append(saved.iloc[loc][["file","group","rate","boundary"]]
                              .assign(outer=folds,expert_fit_half=trained,calibration_medium=medium))
        assert marks.all()
        outputs.append(buffer)
    return outputs,membership


def source_scalar(batch, actual, metadata):
    v = batch.vectors
    error = actual-batch.point
    inner = (v*error.unsqueeze(1)).mean((2,3,4,5))
    matrices = torch.einsum("nacthw,nbcthw->nab",v,v) / v[0,0].numel()
    counts = pd.Series(metadata).map(pd.Series(metadata).value_counts()).to_numpy()
    weights = v.new_tensor(1/counts)
    gram = (matrices*weights[:,None,None]).sum(dim=0).double()
    align = (inner*weights[:,None]).sum(dim=0).double()
    eye = torch.eye(len(gram),device=v.device,dtype=torch.double)
    return torch.linalg.solve(gram+.025*gram.trace().clamp_min(1e-8)*eye,align).float()


def run(seed,budget,smoke):
    torch.backends.cuda.matmul.allow_tf32=False
    data, archive = MatchedWindows(), HiddenArchive()
    out = OUT/f"{seed}_{budget}"
    if not smoke:
        out.mkdir(exist_ok=True,parents=True)
    settings = dict(code=sha_file(__file__),protocol=sha_file(ROOT/"ENSEMBLE_PROTOCOL.md"),source=data.provenance,
                    nested=sha_file(NESTED/str(seed)/"receipt.json"), prefixes=sha_file(BANK/str(seed)/"receipt.json"),
                    native=sha_file(RECORD/"receipt.json"), calibration_seed=seed,budget=budget,arms=list(ARMS))
    plan = out/"definition.json"
    if not smoke:
        if not plan.exists():
            write(plan,settings)
        assert read_json(plan)==settings
    raw,utility,roster,fits,coefs = [],[],[],{},{}
    for f,_ in enumerate(FOLDS):
        a,b,panels,matches,table,*_ = data.fold(f)
        n = len(a.data["rows"])
        selected = matched_ids(matches,n)
        ims,ins = selected["measured"],[i-n for i in selected["numerical"]]
        _,partitions = groups(matches,table)
        expert,membership = nested_bank(seed,f,(a,b),partitions,(ims,ins),archive)
        roster.extend(membership)
        proxy = read_prefix(BANK/str(seed)/str(f)/"observed_prefix")
        joint = compose(cues(a,proxy,expert[0],ims),cues(b,proxy,expert[1],ins))
        y = torch.cat((a.data["y"][ims],b.data["y"][ins]))
        compact = {i:j for j,i in enumerate(selected["mixed"])}
        order = [[compact[i] for i in batch] for batch in ordered_draws(matches,n,budget,seed+f)["mixed"]]
        if smoke:
            for arm in ARMS:
                train_case(out,joint,y,order[:5],[],seed,arm,None,True)
            print("nested ensemble real-data steps",seed,f,len(joint),flush=True)
            return
        files = [*a.data["rows"].iloc[ims].file,*b.data["rows"].iloc[ins].file]
        coefficient = source_scalar(joint,y,files)
        coefs[str(f)] = coefficient.cpu().tolist()
        full = [sources(seed,f,medium)[:2] for medium in MEDIA]
        held = [(p,cues(p,proxy,freeze_experts(p,archive,full))) for p in panels]
        for p,x in held:
            m,h,nm,nh = x.vectors.unbind(1)
            d = torch.einsum("k,nkcthw->ncthw",coefficient,x.vectors)
            for arm,increment in (
                ("ensemble_anchor",torch.zeros_like(d)),("ensemble_measured_expert",m+h),("ensemble_numerical_expert",nm+nh),
                ("ensemble_measured_direct",m),("ensemble_numerical_direct",nm),("ensemble_source_linear",d),
            ):
                point = (x.point+increment).cpu()
                records(raw,p,f,arm,0,seed,point)
                signed_rows(utility,p,arm,"shared",f,seed,0,point,increment.cpu())
        for arm in ARMS:
            loc = out/f"{f}/{arm}"
            loc.mkdir(exist_ok=True,parents=True)
            train_case(loc,joint,y,order,held,seed,arm,sha_file(plan),False)
            fits[f"{f}/{arm}"] = sha_file(loc/"receipt.json")
            for step in [s for s in STEPS if s<=budget]:
                model = net_at(loc,step)
                for p,x in held:
                    d = infer(model,x,arm).cpu()
                    point = x.point.cpu()+d
                    assert torch.equal(point[:,:,0],x.point[:,:,0].cpu())
                    records(raw,p,f,arm,step,seed,point)
                    signed_rows(utility,p,arm,"shared",f,seed,step,point,d)
            print("cross-fit ensemble",seed,f,arm,flush=True)
    values = with_columns(pd.DataFrame(raw))
    keys = ["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not values.duplicated(keys+["lead"]).any() and values.groupby(keys).lead.nunique().eq(20).all()
    values.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.concat(roster).to_csv(out/"nested_roster.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",definition=sha_file(plan),fits=fits,source_coefficients=coefs,
                 updates=len(fits)*budget,new_native_denoises=0,new_confirmation_opened=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    parser.add_argument("--steps",type=int,choices=STEPS,default=480)
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    configure()
    run(args.seed,args.steps,args.smoke)
