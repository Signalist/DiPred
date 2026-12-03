"""Autonomous factorized forecasts and physical-space diagnostics of their orthogonal components."""
import argparse
import copy
import json

import pandas as pd
import torch

from flow import Native
from .conditional_window_score import timing_rows
from .data import Episodes, groups
from .local_pulse_credit import Trajectory
from .parent_innovation_denoising_score import gain_difference
from .patch_coefficient_state import ARMS, RANK, SIZE, patches, project, unpatch
from .score_signed_field import DIMS, PERIODS, evaluate
from .signed_field_recurrence import UNIT
from .train_patch_coefficients import R, TAG, load, paths
from .train_signed_field import TAG as FIELD_TAG, load as field_load, partitions, paths as field_paths


def paired(data, arms, variants):
    output = []
    first,second = variants
    comparisons = [(arm,"simple") for arm in arms]
    for variant in variants:
        spatial = variant+"_spatial"
        comparisons.extend(((spatial,variant+"_instant"),(spatial,variant+"_as_instant"),(spatial,"no_corrector")))
    comparisons.extend(((second+"_spatial",first+"_spatial"),(second+"_instant",first+"_instant")))
    for (dataset,panel), group in data.groupby(["dataset","panel"]):
        for lo,hi in PERIODS:
            selected = group[(group.t>=lo-1)&(group.t<hi)]
            if selected.empty or selected.t.max()!=hi-20:
                continue
            for metric in ("mse","within","frame_difference"):
                matrix = selected.groupby(["condition","file","arm"])[metric].mean().unstack()
                mean = matrix.groupby(level=0).mean().mean()
                for candidate,control in comparisons:
                    gain = gain_difference((-matrix).assign(field_energy=matrix[control]),candidate,control)
                    output.append(dict(dataset=dataset,panel=panel,lo=lo,hi=hi,metric=metric,
                                       candidate=candidate,control=control,value=mean[candidate],
                                       reference=mean[control],**gain))
    return pd.DataFrame(output)


def as_matrix(y):
    n,c,t,h,w = y.shape
    return patches(y.transpose(1,2).reshape(n*t,c,h,w)).flatten(2).reshape(n,t,c*SIZE**2,-1)


@torch.inference_mode()
def diagnose(native,model,dataset,cases,arm,role):
    output = []
    with Trajectory(native) as trace:
        for rows in groups(cases,4):
            seq = dataset.load(rows,200)
            history = seq[:,:,:20].contiguous()
            for t in range(0,200,20):
                trace.stages.clear()
                raw = native(history)
                assert trace.stages == [99,66,33,0]
                h,b = ((v-native.mean)/native.std for v in (history,raw))
                field,q,a,detail = model.parts(h,b)
                basis = q.double()
                pred = a.flatten(3).double()
                rest = detail.double()
                target = as_matrix((seq[:,:,t+20:t+40]-raw)/UNIT).double()
                coord = project(basis,target)
                low = basis @ pred
                spectrum = torch.linalg.eigvalsh(target @ target.transpose(-2,-1))
                energy = lambda v:v.square().mean((1,2,3))
                inner = lambda x,y:(x*y).mean((1,2,3))
                prior_change = coord.diff(dim=1)
                estimated_change = pred.diff(dim=1)
                target_power = energy(target)
                # Every term below has the same denominator of 32 physical patch coordinates.
                values = dict(native_mse=target_power,oracle_capture=spectrum[:,:,-RANK:].sum(-1).mean(1)/(32*128),
                              chart_capture=energy(basis @ coord),predicted_low=energy(low),predicted_detail=energy(rest),
                              low_gain=2*inner(low,target)-energy(low),detail_gain=2*inner(rest,target)-energy(rest),
                              full_gain=target_power-energy(target-as_matrix(field).double()),
                              coefficient_change_power=energy(prior_change)*RANK/32,
                              coefficient_change_gain=(2*inner(estimated_change,prior_change)-energy(estimated_change))*RANK/32)
                # The gains can nearly cancel. Verify closure in units of target energy,
                # including the float32 roundoff of the issued physical field.
                gap = (values["low_gain"]+values["detail_gain"]-values["full_gain"]).abs()
                assert (gap < 1.e-5*(target_power + energy(low) + energy(rest)).clamp_min(1.e-6)).all()
                stats = torch.stack(list(values.values()),1).tolist()
                for row,entry in zip(rows,stats):
                    output.append(dict(dataset=role,arm=arm,file=row["file"],condition=row["re"],origin=row["start"],t=t,
                                       **dict(zip(values,entry))))
                history = (raw+UNIT*field).contiguous()
        assert trace.calls==len(cases)*40
    return pd.DataFrame(output)


@torch.no_grad()
def spatial_impulse(model,h,b):
    """Change one coordinate of only the first innovation, holding all driving fields fixed."""
    def perturb(_,inputs,output):
        modified = output.clone()
        center = (output.size(-2)//2,output.size(-1)//2)
        modified[::h.size(2),0,center[0],center[1]] += 1.
        return modified
    report = {}
    for mode in ("spatial","instant"):
        _,_,before,_ = model.parts(h,b,mode)
        handle = model.innovation.register_forward_hook(perturb)
        try:
            _,_,after,_ = model.parts(h,b,mode)
        finally:
            handle.remove()
        delta = after-before
        row,col = delta.size(-2)//2,delta.size(-1)//2
        outside = delta.clone()
        outside[:,:,:,row,col] = 0.
        report[mode] = dict(initial=delta[:,0].norm().item(),
                            next_neighbor=outside[:,1].norm().item(),
                            fifth_neighbor=outside[:,4].norm().item())
    assert report["spatial"]["initial"]>0 and report["spatial"]["next_neighbor"]>0
    assert report["instant"]["initial"]>0 and report["instant"]["next_neighbor"]==0
    return report


def audit(native,model,seq):
    history = seq[:,:,:20].contiguous()
    raw = native(history)
    h,b = ((v-native.mean)/native.std for v in (history,raw))
    with torch.no_grad():
        field,q,a,e = model.parts(h,b)
        coef = a.flatten(3)
        check = as_matrix(field)
        torch.testing.assert_close(check,q@coef+e)
        # Measure the mathematical chart in float64 and the leakage of the actual
        # issued float32 complement separately. The sampler enables TF32 matmuls.
        basis,detail,coords = q.double(),e.double(),coef.double()
        eye = torch.eye(RANK,device=q.device,dtype=basis.dtype).expand(len(q),1,-1,-1)
        ortho = (project(basis,basis)-eye).abs().max().item()
        leak = project(basis,detail)
        complement = leak.abs().max().item()
        leakage_ratio = (leak.norm()/detail.norm().clamp_min(1.e-12)).item()
        o = torch.linalg.qr(torch.randn(RANK,RANK,device=q.device,dtype=basis.dtype)).Q
        gauge = ((basis@o)@(o.T@coords)-basis@coords).abs().max().item()
        assert ortho<2.e-6 and leakage_ratio<1.e-3 and gauge<1.e-11
        assert torch.equal(unpatch(patches(raw[:,:,0])),raw[:,:,0])
    with Trajectory(native) as trace:
        first,_ = trace.issue(model,None,history,0)
        second,_ = trace.issue(model,None,first,20)
        loss = ((second-seq[:,:,40:60])/UNIT).square().mean()
        parameters = (first,model.transport.weight)
        if model.basis.requires_grad:
            parameters += (model.basis,)
        grads = torch.autograd.grad(loss,parameters)
        assert all(g.norm().item()>0 for g in grads)
    return dict(impulse=spatial_impulse(model,h,b),orthogonality=ortho,complement_dot=complement,complement_leakage_ratio=leakage_ratio,gauge_reconstruction=gauge,
                first_release_grad=grads[0].norm().item(),transition_grad=grads[1].norm().item(),
                basis_grad=grads[2].norm().item() if len(grads)>2 else None,two_window_calls=trace.calls)


def run(seed, source_chart=False, phase="all"):
    if source_chart:
        from .train_source_patch_chart import ARMS as arms, TAG as tag, load as loader, paths as assets
        variants = ("blind","energy")
    else:
        arms,tag,loader,assets = ARMS,TAG,load,paths
        variants = ("public","conditional")
    native = Native()

    active,training,timing = {},{},{}
    for arm in arms:
        net,ledger = loader(arm,seed)
        active[arm] = net
        training[arm] = ledger
        timing[arm] = (net,ledger["weight"],assets(arm,seed)[0].stat().st_size)
    simple,ledger = field_load("simple",seed)
    training["simple"] = ledger
    timing["simple"] = (simple,ledger["weight"],field_paths("simple",seed)[0].stat().st_size)
    assert len({(x["steps"],x["schedule"],x["calls"]) for x in training.values()})==1
    assert len({tuple(x["fit_files"]) for x in training.values()})==1
    from flow import fields,records
    seq = fields([dict(records("development")[0],start=0)],0,60)
    if phase in ("all","verify"):
        report = dict(training=training,verification=audit(native,active[variants[1]+"_spatial"],seq))
        (R/f"{tag}_{seed}_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    if phase in ("all","cost"):
        with torch.inference_mode():
            timing_rows(native,seed,timing,seq[:,:,:20].contiguous()).to_csv(R/f"{tag}_{seed}_runtime.csv",index=False)
    if phase in ("verify","cost"):
        return
    fit,held = partitions(Episodes("dipred","fit"))
    dev = Episodes("dipred","dev")
    for variant in variants:
        altered = copy.copy(active[variant+"_spatial"])
        altered.update = "instant"
        active[variant+"_as_instant"] = altered
    baseline_path = R/f"{FIELD_TAG}_{seed}_windows.csv.gz"
    baseline = None
    if baseline_path.is_file():
        baseline = pd.read_csv(baseline_path).query('arm in ["no_corrector","simple"]')
    data,geometry = [],[]
    if baseline is not None:
        data.append(baseline)
    for role,ds in (("source_selection",held),("development",dev)):
        panels = [("paired400",ds.cases(400,"dev"),400)]
        if role=="development":
            panels.append(("long800",ds.cases(800,"dev"),800))
        for panel,cases,horizon in panels:
            if baseline is None:
                from .reflected_residual_training import Reference
                comparators = dict(simple=simple,no_corrector=Reference(None))
            else:
                original = baseline[(baseline.dataset==role)&(baseline.panel==panel)&(baseline.arm=="simple")]
                assert {(x["file"],x["start"]) for x in cases}==set(zip(original.file,original.origin))
                comparators = {}
            for arm,model in {**active,**comparators}.items():
                scores = evaluate(native,model,ds,cases,horizon,arm)
                data.append(scores.assign(dataset=role,panel=panel,seed=seed))
            print(role,panel,len(cases),flush=True)
    data = pd.concat(data,ignore_index=True)
    data.to_csv(R/f"{tag}_{seed}_windows.csv.gz",index=False)
    effects = paired(data,arms,variants)
    effects.to_csv(R/f"{tag}_{seed}_paired.csv",index=False)
    for role,ds in (("source_training_files",fit),("source_selection",held),("development",dev)):
        cases = ds.cases(200,"dev")
        for arm in arms:
            geometry.append(diagnose(native,active[arm],ds,cases,arm,role))
    geometry = pd.concat(geometry,ignore_index=True)
    geometry.to_csv(R/f"{tag}_{seed}_geometry.csv.gz",index=False)
    print(effects.query('panel=="paired400" and lo==21 and hi==200 and metric=="mse"').to_string(index=False),flush=True)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--source-chart",action="store_true")
    parser.add_argument("--phase",choices=("all","metrics","verify","cost"),default="all")
    args = parser.parse_args()
    run(args.seed,args.source_chart,args.phase)
