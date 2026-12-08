"""Compare physical-innovation and residual-innovation parameterizations on real fields."""

from fit_driven import BASE, OUT as DRIVEN, evaluation_inputs, restore, training_inputs

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from boundary_edges import Fold
from data_band import MatchedWindows
from driven_state import predict
from edge_state import expand, lag_fields, trailing
from episode_model import UNIT, coarse
from fit_age_probe import OUT as AGE, check_pair, common_leads, source_observation
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import OUT as EDGE
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import RECORD, HiddenArchive
from physical_fields import KEYS, SCOPES
from physical_scores import fit_scores
from probe_innovations import apply, recursive, truth_target
from probe_transition import execute, observations, solve
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from support_age import compute
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"fit"
METHODS = ("readout_direct","rollout_residual","rollout_physical","rollout_motion")


def phases(rate):
    return (slice(0,20,2), slice(1,20,2)) if rate == 1 else (slice(None),)


def feature_field(data, ids, sample, action, lead):
    q0 = data.query[ids][:,:,lead]
    field = coarse(data.anchor[ids][:,:,lead])
    shared = torch.cat(((lag_fields(field)/UNIT).asinh(),q0[:,6:17]),dim=1)
    records = torch.cat([torch.cat((s.keys[ids],s.field(action)[ids]),dim=1)
                         for s in (sample[(1,"earlier")],sample[(1,"recent")])],dim=2)
    support = records.flatten(1,2).unsqueeze(2).expand(-1,-1,shared.size(2),-1,-1)
    return torch.cat((shared,shared-trailing(shared,1),support,torch.ones_like(shared[:,:1])),dim=1)[:,:,1:]


def fit_kernel(error, meta):
    inputs,labels,weights_ = [],[],[]
    for rate, group in meta.groupby("rate"):
        r = error[group.index.to_numpy()][:,:,common_leads(rate)]
        x,y = observations(r)
        inputs.append(x)
        labels.append(y)
        weights_.append(x.new_tensor(1/group.groupby("file").file.transform("size").to_numpy()))
    return solve(torch.cat(inputs),torch.cat(labels),torch.cat(weights_),list(range(18)))


class NormalEquations:
    def __init__(self, example):
        width = 2*example.size(1)
        self.gram = example.new_zeros((width,width),dtype=torch.float64)
        self.rhs = example.new_zeros(width,dtype=torch.float64)
        self.width = width

    def add(self, weights_, features, target):
        a = (features.double()*weights_[:,None,None]).flatten(0,1)
        b = (target.double()*weights_[:,None]).flatten()
        self.gram += a.mT@a
        self.rhs += a.mT@b

    def solution(self, example):
        reg = .002*self.gram.diag().mean().clamp_min(1e-18)
        mat = self.gram+reg*torch.eye(self.width,dtype=self.gram.dtype,device=example.device)
        return torch.linalg.solve(mat,self.rhs).reshape(-1,2).to(example)


def accumulate(problems, kernel, q, speed, initial, truth, sample, motion):
    n,c,t,h,w = q.shape
    eye = torch.eye(2,dtype=q.dtype,device=q.device).reshape(1,1,2,2,1,1)
    prior = coarse(speed)
    target = coarse(truth)
    for ids in torch.arange(n,device=q.device).split(8):
        packed = q.new_zeros((len(ids),c,2,2,h,w))
        moved = torch.zeros_like(packed)
        r = initial[ids]
        v = prior[ids,:,:1]+r
        size = len(ids)
        for t0 in range(t):
            r,v = (execute(kernel,x) for x in (r,v))
            inj = q[ids,:,t0].reshape(size,c,1,1,h,w)*eye
            control = motion[ids,:,t0].reshape(size,c,1,1,h,w)*eye
            packed = execute(kernel,packed.reshape(size*c*2,2,1,h,w)).reshape_as(packed)+inj
            moved = execute(kernel,moved.reshape(size*c*2,2,1,h,w)).reshape_as(moved)+control
            raw = inj.permute(0,3,4,5,1,2).reshape(size,2*h*w,2*c)
            propagated = packed.permute(0,3,4,5,1,2).reshape_as(raw)
            physical_control = moved.permute(0,3,4,5,1,2).reshape_as(raw)
            y = target[ids,:,t0+1:t0+2]
            residual = y-prior[ids,:,t0+1:t0+2]
            targets = (residual, residual-r, y-v, y-v)
            for name,q0,z in zip(METHODS,(raw,propagated,propagated,physical_control),targets):
                problems[name].add(sample[ids],q0,z.flatten(1))


def fit_models(data, target, seed, sample, meta, fold):
    residual = coarse(target-data.anchor)
    transferred, saved, fitted = {}, {}, []
    for medium,whole in meta.groupby("medium"):
        kernel = fit_kernel(residual,whole)
        kernel_records = pd.DataFrame(kernel.flatten().cpu().numpy(),columns=["weight"])
        fitted.append(kernel_records.assign(fold=fold,medium=medium,index=kernel_records.index,kind="kernel"))
        item_weight = (1/whole.groupby("file").file.transform("size")).to_dict()
        example = feature_field(data,whole.index[:1].tolist(),sample,"signed",slice(None))
        problems = {a:NormalEquations(example) for a in METHODS}
        for rate, rows in whole.groupby("rate"):
            ids = rows.index.tolist()
            w = example.new_tensor([item_weight[i] for i in ids]).sqrt()
            for lead in phases(rate):
                q = feature_field(data,ids,sample,"signed",lead)
                motion = feature_field(data,ids,sample,"motion",lead)
                forecast = data.anchor[ids][:,:,lead]
                y = target[ids][:,:,lead]
                fresh = seed[ids][:,:,lead][:,:,:1]
                accumulate(problems,kernel,q,forecast,fresh,y,w,motion)
        models = {name:problem.solution(example) for name,problem in problems.items()}
        transferred[medium],saved[medium] = kernel,models
        for arm,value in models.items():
            frame = pd.DataFrame(value.flatten().cpu().numpy(),columns=["weight"])
            fitted.append(frame.assign(fold=fold,medium=medium,index=frame.index,kind=arm))
    return transferred,saved,pd.concat(fitted,ignore_index=True)


def score_coordinates(panel, packet, meta, matched_kernel, fold):
    fast,slow = [],[]
    for _,group in meta.groupby(["file","boundary"]):
        f,s = group.sort_values("rate").index.tolist()
        fast.append(f)
        slow.append(s)
    ordered = meta.iloc[fast][KEYS].reset_index(drop=True)
    p,q = (coarse(packet.anchor[ids][:,:,common_leads(rate)]).double() for ids,rate in ((fast,1),(slow,2)))
    y = coarse(panel.data["y"][fast][:,:,common_leads(1)]).double()
    kernel = matched_kernel.double()
    a,b = (truth_target(kernel,data,"innovation") for data in (y-p,y-q))
    jp,jq = (truth_target(kernel,data,"innovation") for data in (p,q))
    physical = truth_target(kernel,y,"innovation")
    torch.testing.assert_close(a+jp,physical,atol=1e-12,rtol=1e-9)
    torch.testing.assert_close(b+jq,physical,atol=1e-12,rtol=1e-9)
    torch.testing.assert_close(a-b,jq-jp,atol=1e-12,rtol=1e-9)
    dims = (1,2,3,4)
    a2,b2 = a.square().mean(dims),b.square().mean(dims)
    return ordered.assign(scope=panel.scope,fold=fold,
                          fast_power=a2.cpu().numpy(),slow_power=b2.cpu().numpy(),
                          pair_cosine=((a*b).mean(dims)/(a2*b2).clamp_min(1e-24).sqrt()).cpu().numpy(),
                          rate_difference=(a-b).square().mean(dims).cpu().numpy(),
                          physical_innovation_power=physical.square().mean(dims).cpu().numpy())


def execute_model(panel,case,meta,seed,sample,kernels,models,fold,raw):
    emitted = {arm:torch.empty_like(case.anchor) for arm in METHODS}
    medium = meta.medium.iloc[0]
    kernel = kernels[medium]
    for rate, rows in meta.groupby("rate"):
        ids = rows.index.tolist()
        for phase in phases(rate):
            signature = {a:feature_field(case,ids,sample,a,phase) for a in ("signed","motion")}
            c = coarse(case.anchor[ids][:,:,phase])
            f = seed[ids][:,:,phase][:,:,:1]
            for arm in METHODS:
                q = signature["motion" if arm=="rollout_motion" else "signed"]
                piece = apply(q,models[medium][arm])
                if arm=="readout_direct":
                    residual = torch.cat((f,piece),dim=2)
                elif arm=="rollout_residual":
                    residual = recursive(kernel,f,piece)
                else:
                    physical = recursive(kernel,c[:,:,:1]+f,piece)
                    residual = physical-c
                emitted[arm][ids,:,phase] = case.anchor[ids][:,:,phase]+expand(residual)
    for a,field in emitted.items():
        assert field.isfinite().all()
        records(raw,panel,fold,a,1,42,field.cpu())
    records(raw,panel,fold,BASE,0,42,case.anchor.cpu())


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    previous = EDGE/"42"
    run = DRIVEN/"42_240"
    anchors = checked(run,"physical_leads.csv.gz")
    roster = checked(previous,"roster.csv.gz")
    source, archive = MatchedWindows(),HiddenArchive()
    coverage,basis,experts,aux = map(verify,(COVERAGE,BASIS,EXPERTS,AUX))
    baseline,model_ids = reference_receipts()
    combination = weights()
    design = dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PROTOCOL.md"),
                  same_age=sha_file(AGE/"receipt.json"),data=source.provenance,baseline=model_ids,
                  modes=list(METHODS),shared_step_s=.04)
    write(OUT/"definition.json",design)
    raw,matrices,coordinates = [],[],[]
    for fold in range(len(FOLDS)):
        bank = Fold(fold,source.fold(fold))
        item,target,_,held = batches(bank,archive,fold,coverage,basis,experts)
        model = FrozenReference(fold,baseline)
        short = auxiliary(fold,aux)["forward"]
        training,meta = training_inputs(bank,fold,archive,item,target,model.replay(item)[1],combination,short)
        x = source_observation(bank,roster[roster.fold.eq(fold)&roster.split.eq("source")],meta)
        aux_input = compute(short,x,x.new_tensor(meta.rate.to_numpy()))
        init = restore(run/str(fold)/"driven_recurrent",240)
        initial = coarse(predict(init,training,"driven_recurrent")[1])
        kernels,heads,coeffs = fit_models(training,target,initial,aux_input,meta,fold)
        matrices.append(coeffs)
        for panel,item,p in held:
            if panel.scope not in SCOPES:
                continue
            expert = p if panel.scope==SCOPES[0] else model.replay(item)[1]
            data,_,rows = evaluation_inputs(panel,item,fold,expert,combination,archive,short)
            x = panel.data["x"]
            assert check_pair(x,panel.data["y"],rows)==len(rows)//2
            support = compute(short,x,x.new_tensor(rows.rate.to_numpy()))
            starts = coarse(predict(init,data,"driven_recurrent")[1])
            coordinates.append(score_coordinates(panel,data,rows,kernels[rows.medium.iloc[0]],fold))
            execute_model(panel,data,rows,starts,support,kernels,heads,fold,raw)
        print(f"Fold {fold}: same physical transition, four matched full-window fits.",flush=True)
    values = with_columns(pd.DataFrame(raw))
    anchor_parity(values,anchors,BASE,BASE)
    choices = [(a,b) for a in METHODS for b in (BASE,"pure_history","native","simple_refit","dipred_expert")]
    choices.extend(("rollout_physical",b) for b in ("rollout_residual","rollout_motion","readout_direct"))
    full = pd.concat((values,anchors[anchors.arm.isin(("pure_history","native","simple_refit","dipred_expert"))]),ignore_index=True)
    table = fit_scores(full,choices,(1,))
    table.to_csv(OUT/"paired.csv",index=False)
    values.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(matrices,ignore_index=True).to_csv(OUT/"weights.csv.gz",index=False,compression=GZIP)
    diagnostic = pd.concat(coordinates,ignore_index=True)
    diagnostic.to_csv(OUT/"paired_innovation_coordinates.csv",index=False)
    cols = ["pair_cosine","fast_power","slow_power","rate_difference","physical_innovation_power"]
    diagnostic.groupby(["scope","file"])[cols].mean().groupby(level=0).mean().to_csv(OUT/"coordinate_summary.csv")
    save_receipt(OUT,"receipt.json",definition=sha_file(OUT/"definition.json"),
                 physical_translation_identity_verified=True,new_native_denoises=0,new_confirmation_opened=0)
    print(table.query('view=="full" and rate==0 and metric=="mse"')[
        ["scope","arm","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
