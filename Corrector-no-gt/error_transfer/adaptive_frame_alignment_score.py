"""Test continuously aligned residuals against matched natural and counterfactual rollouts."""
import argparse
import json
from contextlib import contextmanager

import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .adaptive_frame_alignment import ARMS, FRAMES, MAX_SHIFT, R, TAG, model_for
from .boundary_supervision import release
from .conditional_window_score import rollout_rows
from .data import Episodes, groups
from .history_perturbation_score import aggregate, outpath, runtime, score, summarize
from .matched_full_score import KEYS
from .multiscale_residual_score import NativeOnly
from .output_residual_score import save
from .parent_innovation_denoising_score import gain_difference
from .six_window_feedback import LEADS
from .conditional_window_corrector import plan_for

LEARNERS = ("aligned", "tangent")
TRAINED = (*ARMS, "simple")
PULSES = (20, 80, 160)
ACTIONS = ("aligned", "zero_shift", "spatial_mean", "opposite", "same_weights_tangent")
BATCH = 4
FIT_BATCHES = 16


def normal_tables(native, dev, seed):
    data = {}
    for arm in TRAINED:
        _, initial = model_for(native, seed, arm)
        model, last = model_for(native, seed, arm, True)
        normal = outpath(seed, arm, "normal", "parts", TAG)
        fixed = outpath(seed, arm, "last", "parts", TAG)
        if initial["selected"] == last["steps"]:
            fixed = normal
        elif not fixed.is_file():
            rows, _ = rollout_rows(native, dev, model)
            save(rows, fixed, last)
        expected = initial["sha256"] if fixed == normal else last["sha256"]
        actual = pd.read_csv(fixed)
        assert len(actual) == 144 and actual.weight_sha256.eq(expected).all() and actual.batch_size.eq(BATCH).all()
        data[arm] = actual.groupby(["condition", "file", "lo", "hi"]).mse.mean()
    frame = pd.DataFrame(data)
    rows = []
    for (lo, hi), group in frame.groupby(level=["lo", "hi"]):
        for control in TRAINED[1:]:
            values = (-group).assign(field_energy=group[control])
            rows.append(dict(seed=seed, lo=lo, hi=hi, candidate="aligned", control=control,
                             **gain_difference(values,"aligned",control)))
    return rows


def three_way(native, dev, seeds):
    bare = R / f"{TAG}_no_corrector_parts.csv.gz"
    if not bare.is_file():
        rows, _ = rollout_rows(native, dev, NativeOnly())
        save(rows, bare, dict(sha256=sha(CHECKPOINT)))
    native_rows = pd.read_csv(bare)
    assert len(native_rows) == 144 and native_rows.weight_sha256.eq(sha(CHECKPOINT)).all()
    result = []
    for seed in seeds:
        blend = native_rows[KEYS+["mse"]].rename(columns={"mse":"no_corrector"})
        for arm in ("simple","aligned"):
            table = pd.read_csv(outpath(seed, arm, "normal", "parts", TAG))
            assert table.weight_sha256.eq(model_for(native, seed, arm)[1]["sha256"]).all()
            blend = blend.merge(table[KEYS+["mse"]].rename(columns={"mse":arm}), on=KEYS, validate="one_to_one")
        for (lo, hi), frame in blend.groupby(["lo","hi"]):
            levels = aggregate(frame, ["no_corrector","simple","aligned"])
            for re, v in [("equal_Re",levels.mean()), *levels.iterrows()]:
                result.append(dict(seed=seed,lo=lo,hi=hi,condition=re,**v.to_dict()))
    pd.DataFrame(result).to_csv(R / f"{TAG}_three_way.csv",index=False)


@contextmanager
def intervention(block, action):
    expected = block.arm
    hook = None

    def change(_, args, logits):
        if action == "zero_shift":
            return torch.zeros_like(logits)
        if action == "opposite":
            return -logits
        # Hold the per-frame, per-group displacement mean fixed across spatial positions.
        return logits.tanh().mean(dim=(2,3),keepdim=True).atanh().expand_as(logits)

    if action == "same_weights_tangent":
        block.arm = "tangent"
    elif action != "aligned":
        hook = block.displacement.register_forward_hook(change)
    try:
        yield
    finally:
        block.arm = expected
        if hook is not None:
            hook.remove()


def telemetry(logits):
    x = MAX_SHIFT*logits.tanh()
    d = x.unflatten(0, (-1, FRAMES))
    t = torch.arange(FRAMES,device=x.device).reshape(1,FRAMES,1,1,1)
    position = t+d
    delta = position.clamp(0,FRAMES-1)-t
    centered = delta-delta.mean(dim=(3,4),keepdim=True)
    axes = (1,2,3,4)
    return torch.stack((d.square().mean(axes),delta.square().mean(axes),
                        centered.square().mean(axes), (delta-d).abs().gt(1.e-5).float().mean(axes)),dim=1)


def physics(correction, target, parent_corrections, shape):
    movement = correction-parent_corrections
    error = correction-target
    wave = correction[:, :, 4:]-correction[:, :, :-4]
    actual = target[:, :, 4:]-target[:, :, :-4]
    return torch.stack((error.square().mean(shape), (wave-actual).square().mean(shape),
                        actual.square().mean(shape), (wave*actual).mean(shape),
                        movement.square().mean(shape)),dim=1)


@torch.inference_mode()
def probes(native, data, seed, role):
    heads = {a:model_for(native, seed, a, a in TRAINED) for a in (*TRAINED,"parent")}
    base = heads["parent"][0]
    aligned = heads["aligned"][0]
    stages, decoder, displacement = [], [], []
    calls = 0
    rows, offsets = [], []
    dimensions = (1,2,3,4)

    def visit(_, args):
        nonlocal calls
        if not stages:
            assert args[0].count_nonzero() == 0
        stages.append(int(args[1][0]))
        calls += len(args[0])

    stage_hook = native.net.net.register_forward_pre_hook(visit)
    feature_hook = native.net.net.out.register_forward_pre_hook(lambda _, x: decoder.append(x[0]))
    offset_hook = aligned.blocks[-1].displacement.register_forward_hook(lambda _, x, y: displacement.append(y))
    if role == "fit":
        batches = [(i,batch,burn,20*(burn+LEADS)) for i,(batch,burn) in enumerate(plan_for(data,seed)[:FIT_BATCHES])]
    else:
        batches = [(i,batch,0,200) for i,batch in enumerate(groups(data.cases(200,"dev"),BATCH))]
    extra = 0
    try:
        for i,batch,burn,horizon in batches:
            seq = data.load(batch,horizon)
            prefix = seq[:, :, :FRAMES].contiguous()
            h = prefix
            scope = {a:m.prepare(prefix) for a,(m,_) in heads.items()}
            keys = [dict(file=r["file"], condition=r["re"], origin=r["start"], batch=i) for r in batch]
            pulse_scope = aligned.prepare(prefix.repeat(len(ACTIONS),1,1,1,1)) if role=="dev" else None
            for t in range(0,horizon,FRAMES):
                stages.clear()
                decoder.clear()
                raw,a,b = base.issue(native,scope["parent"],h,t)
                assert stages == [99,66,33,0] and len(decoder) == 4
                nominal = a+b
                if t>=burn*FRAMES:
                    output = seq[:, :, FRAMES+t:2*FRAMES+t]
                    truth = output-raw
                    predictions = {"parent":nominal}
                    feature = decoder[-1]
                    for arm in ("tangent","field","simple"):
                        result = heads[arm][0](scope[arm],h,raw,t,feature)
                        predictions[arm] = result if arm == "simple" else result[0]+result[1]
                    for action in ACTIONS:
                        displacement.clear()
                        with intervention(aligned.blocks[-1],action):
                            move, res = aligned(scope["aligned"],h,raw,t,feature)
                        predictions[action] = move+res
                        if action=="aligned":
                            assert len(displacement)==1
                            for key,values in zip(keys,telemetry(displacement[0]).tolist()):
                                offsets.append(dict(**key,seed=seed,role=role,t=t,
                                                    **dict(zip(("asked_msq","used_msq","spatial_msq","clip_fraction"),values))))
                    for arm,prediction in predictions.items():
                        for key,m in zip(keys,physics(prediction,truth,nominal,dimensions).tolist()):
                            rows.append(dict(**key,seed=seed,role=role,t=t,scope="current",arm=arm,
                                             **dict(zip(("mse","four_frame_mse","four_frame_energy","signed_dot",
                                                         "correction_distance"),m))))
                    if role=="dev" and t in PULSES:
                        histories = torch.cat(tuple(raw+predictions[a] for a in ACTIONS)).contiguous()
                        displacement.clear()
                        stages.clear()
                        decoder.clear()
                        future, new_raw = release(aligned,native,pulse_scope,histories,t+FRAMES)
                        assert stages == [99,66,33,0]
                        extra += 4*len(histories)
                        actual = seq[:, :, 2*FRAMES+t:3*FRAMES+t]
                        repeats = (len(ACTIONS),1,1,1,1)
                        errors = future-actual.repeat(*repeats)
                        out = torch.stack((errors.square().mean(dimensions),
                                           (new_raw-actual.repeat(*repeats)).square().mean(dimensions),
                                           (future-future[:len(batch)].repeat(*repeats)).square().mean(dimensions)),dim=1)
                        for action,values in zip(ACTIONS,out.reshape(len(ACTIONS),len(batch),3).tolist()):
                            for key,m in zip(keys,values):
                                rows.append(dict(**key,seed=seed,role=role,t=t,scope="next",arm=action,
                                                 mse=m[0],next_native_mse=m[1],next_response=m[2]))
                h = (raw+nominal).contiguous()
    finally:
        offset_hook.remove()
        feature_hook.remove()
        stage_hook.remove()
    core_calls = sum(len(batch)*4*(h//FRAMES) for _,batch,_,h in batches)
    assert calls == core_calls+extra
    if role=="dev":
        assert extra == sum(len(batch)*4*len(ACTIONS)*len(PULSES) for _,batch,_,_ in batches)
    else:
        assert extra == 0
    return rows,offsets,dict(seed=seed,role=role,common_calls=core_calls,pulse_calls=extra,
                             checkpoints={k:m["sha256"] for k,(_,m) in heads.items()})


def summarize_probes(rows, offsets):
    compare, summary = [], []
    for key, table in rows.groupby(["seed","role","scope"]):
        seed, role, scope = key
        if role == "dev":
            table = table[table.t.ge(20)]
        if scope == "next":
            metrics=("mse","next_native_mse","next_response")
        else:
            metrics=("mse","four_frame_mse","four_frame_energy","signed_dot","correction_distance")
        for arm, q in table.groupby("arm"):
            field = aggregate(q,list(metrics))
            for name,m in [("equal_Re",field.mean()),*field.iterrows()]:
                summary.append(dict(seed=seed,role=role,scope=scope,arm=arm,condition=name,**m.to_dict()))
        for metric in ("mse","next_native_mse") if scope=="next" else ("mse","four_frame_mse"):
            indexed = table.groupby(["condition","file","arm"])[metric].mean().unstack("arm")
            for ref in sorted(set(indexed.columns)-{"aligned"}):
                data = (-indexed).assign(field_energy=indexed[ref])
                compare.append(dict(seed=seed,role=role,scope=scope,metric=metric,candidate="aligned",control=ref,
                                    **gain_difference(data,"aligned",ref)))
    selected = pd.DataFrame(compare)
    selected.to_csv(R / f"{TAG}_probe_paired.csv",index=False)
    pd.DataFrame(summary).to_csv(R / f"{TAG}_probe_summary.csv",index=False)
    stats = []
    for (seed,role), q in offsets.groupby(["seed","role"]):
        if role=="dev":
            q = q[q.t.ge(20)]
        vals=aggregate(q,["asked_msq","used_msq","spatial_msq","clip_fraction"])
        for condition,v in [("equal_Re",vals.mean()),*vals.iterrows()]:
            stats.append(dict(seed=seed,role=role,condition=condition,requested_rms=v.asked_msq**.5,
                              physical_rms=v.used_msq**.5,spatial_rms=v.spatial_msq**.5,
                              clipped_pct=100*v.clip_fraction))
    pd.DataFrame(stats).to_csv(R / f"{TAG}_offset_summary.csv",index=False)
    print(selected.round(5).to_string(index=False),flush=True)


ORACLE_STEPS = 24


def oracle_release(model, context, history, raw, feature, lead, logits, arm):
    block = model.blocks[-1]
    original = block.arm
    block.arm = arm
    replace = block.displacement.register_forward_hook(lambda _, args, output: logits)
    try:
        a, b = model(context,history,raw,lead,feature)
        return a+b
    finally:
        replace.remove()
        block.arm = original


def fit_displacement(model, context, history, raw, feature, lead, truth, zero, arm):
    with torch.enable_grad():
        logits = zero.detach().clone().requires_grad_(True)
        optimizer = torch.optim.Adam([logits],lr=.09)
        for _ in range(ORACLE_STEPS):
            optimizer.zero_grad(set_to_none=True)
            prediction = oracle_release(model,context,history,raw,feature,lead,logits,arm)
            loss = ((prediction-truth)/context[1]).square().mean()
            loss.backward()
            assert logits.grad is not None
            optimizer.step()
    return oracle_release(model,context,history,raw,feature,lead,logits.detach(),arm), logits.detach()


@torch.no_grad()
def oracle(native, dev, seed):
    anchor, anchor_meta = model_for(native,seed,"parent")
    head, head_meta = model_for(native,seed,"aligned",True)
    head.requires_grad_(False)
    stages, feature, displacement = [], [], []
    calls, fits = 0, 0
    outputs = []
    shape = (1,2,3,4)

    def visit(_, args):
        nonlocal calls
        if not stages:
            assert args[0].count_nonzero()==0
        stages.append(int(args[1][0]))
        calls += len(args[0])

    handles = [native.net.net.register_forward_pre_hook(visit),
               native.net.net.out.register_forward_pre_hook(lambda _,x: feature.append(x[0]))]
    try:
        for batch in groups(dev.cases(200,"dev"),BATCH):
            seq = dev.load(batch,200)
            history = seq[:,:,:FRAMES].contiguous()
            ctx = head.prepare(history)
            nominal_ctx = anchor.prepare(history)
            for t in range(0,180,FRAMES):
                stages.clear()
                feature.clear()
                raw,base,detail = anchor.issue(native,nominal_ctx,history,t)
                assert stages==[99,66,33,0] and len(feature)==4
                if t in PULSES:
                    truth = seq[:,:,FRAMES+t:2*FRAMES+t]-raw
                    displacement.clear()
                    observe = head.blocks[-1].displacement.register_forward_hook(lambda _,x,y: displacement.append(y))
                    try:
                        u,v = head(ctx,history,raw,t,feature[-1])
                    finally:
                        observe.remove()
                    assert len(displacement)==1
                    online = displacement[0]
                    zero = torch.zeros_like(online)
                    zero_release = oracle_release(head,ctx,history,raw,feature[-1],t,zero,"aligned")
                    predictions = {"deployed":(u+v,online),"zero_shift":(zero_release,zero)}
                    for arm in ARMS:
                        value, logits = fit_displacement(head,ctx,history,raw,feature[-1],t,truth,zero,arm)
                        predictions[f"{arm}_fit"] = value,logits
                        fits += len(batch)
                    _, tap = predictions["aligned_fit"]
                    predictions["reversed_fit"] = oracle_release(head,ctx,history,raw,feature[-1],t,-tap,"aligned"),-tap
                    for arm,(prediction,logits) in predictions.items():
                        values = physics(prediction,truth,zero_release,shape)
                        motion = telemetry(logits)
                        assert torch.isfinite(values).all() and torch.isfinite(motion).all()
                        for r,m,shift in zip(batch,values.tolist(),motion.tolist()):
                            outputs.append(dict(seed=seed,file=r["file"],condition=r["re"],origin=r["start"],t=t,arm=arm,
                                                mse=m[0],four_frame_mse=m[1],effect_energy=m[4],rms_shift=shift[1]**.5))
                history = (raw+base+detail).contiguous()
    finally:
        for handle in handles:
            handle.remove()
    cases = len(dev.cases(200,"dev"))
    assert calls==cases*9*4 and fits==cases*len(PULSES)*len(ARMS)
    return outputs,dict(seed=seed,role="dev",native_calls=calls,oracle_steps=ORACLE_STEPS,
                        optimized_case_windows=fits,anchor=anchor_meta["sha256"],model=head_meta["sha256"])


def summarize_oracle(rows):
    out = []
    for seed,section in rows.groupby("seed"):
        for metric in ("mse","four_frame_mse"):
            values = section.groupby(["condition","file","arm"])[metric].mean().unstack("arm")
            references = {"aligned_fit":("zero_shift","deployed","tangent_fit","field_fit","reversed_fit"),
                          "tangent_fit":("zero_shift",), "field_fit":("zero_shift",)}
            for candidate, controls in references.items():
                for control in controls:
                    t = (-values).assign(field_energy=values[control])
                    out.append(dict(seed=seed,metric=metric,candidate=candidate,control=control,
                                    **gain_difference(t,candidate,control)))
    table = pd.DataFrame(out)
    table.to_csv(R / f"{TAG}_oracle_paired.csv",index=False)
    print(table.round(5).to_string(index=False),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("score","summary","probe","oracle","runtime"))
    p.add_argument("--seeds",type=int,nargs="+",default=(42,))
    a=p.parse_args()
    if a.task=="summary":
        summarize(a.seeds,TAG,LEARNERS,model_for)
        raise SystemExit
    native = Native()
    dev = Episodes("dipred","dev")
    if a.task=="probe":
        source = Episodes("dipred","fit")
        rows,offsets,budget=[],[],[]
        for seed in a.seeds:
            for role,data in (("fit",source),("dev",dev)):
                m,x,b=probes(native,data,seed,role)
                rows.extend(m)
                offsets.extend(x)
                budget.append(b)
        table,geometry = pd.DataFrame(rows),pd.DataFrame(offsets)
        table.to_csv(R / f"{TAG}_probe_files.csv.gz",index=False)
        geometry.to_csv(R / f"{TAG}_offset_files.csv.gz",index=False)
        (R / f"{TAG}_probe_budget.json").write_text(json.dumps(budget,indent=2)+"\n")
        summarize_probes(table,geometry)
    elif a.task == "oracle":
        rows, manifests = [], []
        for seed in a.seeds:
            measured, budget = oracle(native,dev,seed)
            rows.extend(measured)
            manifests.append(budget)
        table = pd.DataFrame(rows)
        table.to_csv(R / f"{TAG}_oracle_files.csv.gz",index=False)
        (R / f"{TAG}_oracle_budget.json").write_text(json.dumps(manifests,indent=2)+"\n")
        summarize_oracle(table)
    elif a.task == "score":
        fixed=[]
        for seed in a.seeds:
            score(native,dev,seed,TAG,LEARNERS,model_for)
            fixed.extend(normal_tables(native,dev,seed))
        three_way(native,dev,a.seeds)
        pd.DataFrame(fixed).to_csv(R / f"{TAG}_fixed_paired.csv",index=False)
    else:
        for seed in a.seeds:
            runtime(native,dev,seed,TAG,LEARNERS,model_for)
