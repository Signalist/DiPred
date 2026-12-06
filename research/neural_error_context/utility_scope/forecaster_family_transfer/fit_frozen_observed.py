"""Test held forecaster information after locking a stronger shared X-only point."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_family import FAMILIES, GROUPS, HERE, Readout, audit, fixed_units, load_head, pack
from fit_family import relation_plans, reports, schedule, validation_plan
from kinematics_data import device, digest
from observed_data import Families, build

ARMS = ("signed","motion","shuffled","disagreement","queryless")


@torch.inference_mode()
def archive_point(pools, point):
    for pool in pools:
        chunks = []
        for i in range(0,len(pool["x"]),32):
            ix = np.arange(i,min(len(pool["x"]),i+32))
            f, last, _, scale = pack(pool,ix,None,"history")
            with torch.autocast("cuda",dtype=torch.bfloat16):
                d,_ = point(f)
            chunks.append(last+scale*d)
        pool["anchor"] = torch.cat(chunks)


def fields(pool, ix, plan, arm):
    f, _, goal, scale = pack(pool,ix,plan,"signed" if arm=="queryless" else arm)
    if arm=="queryless":
        v,_,_,_ = pack(pool,ix,plan,"history")
        # 32 prefix, 2 physical last, 1 scale, then 8 changes and 8 displacements.
        f = torch.cat((f[:,:35],v[:,35:51],f[:,51:]),dim=1)
    return f,pool["anchor"][ix],goal,scale


def train(root, pools, fold, arm, seed, units, draws, checks):
    torch.manual_seed(seed)
    head = Readout().cuda().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(head.parameters(),lr=.0015,weight_decay=.0005)
    plans = relation_plans(fold,"fit")
    rng = np.random.default_rng(seed+131)
    records = []
    fingerprint = hashlib.sha256()
    weights = {}
    stem = None
    for step,selection in enumerate(draws,1):
        inputs = []
        for pool, ix in zip(pools,selection):
            rows = plans[rng.integers(0,len(plans),len(ix))]
            assert not (rows==fold).any()
            fingerprint.update(ix.astype(np.int64).tobytes())
            fingerprint.update(rows.tobytes())
            inputs.append(fields(pool,ix,torch.as_tensor(rows,device="cuda"),arm))
        f,centre,target,scale = [torch.cat(v) for v in zip(*inputs)]
        fixed = torch.cat([v[ix] for v,ix in zip(units,selection)])
        with torch.autocast("cuda",dtype=torch.bfloat16):
            correction,state = head(f)
        update = scale*correction
        out = centre+update
        if step==1:
            assert torch.equal(out,centre)
        by_lead = (out-target).square().mean((1,3,4))
        loss = (by_lead.mean(1)/fixed).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if step==3:
            stem = float(head.stem[0].weight.grad.norm())
            assert stem>0
        grad = torch.nn.utils.clip_grad_norm_(head.parameters(),3.0)
        optimizer.step()
        with torch.no_grad():
            info = torch.cat((torch.stack((loss,grad,state.float().var(dim=1).mean(),
                                            update.square().mean())),by_lead.mean(0))).cpu().tolist()
        assert np.isfinite(info).all()
        records.append([step,*info])
        if step in checks:
            path = root/f"{arm}_{step}.pt"
            torch.save(head.state_dict(),path)
            weights[str(step)] = digest(path)
            print(root.name,arm,step,round(float(np.mean(info[4:])),8),flush=True)
    columns = ("step","loss","gradient_norm","state_variance","correction_energy","lead1","lead2","lead3","lead4")
    pd.DataFrame(records,columns=columns).to_csv(root/f"{arm}_training.csv",index=False)
    return dict(schedule=fingerprint.hexdigest(),weights=weights,stem_gradient=stem,
                trainable=sum(v.numel() for v in head.parameters()))


@torch.inference_mode()
def evaluate(root, pool, index, fold, arm, step, weight_hash):
    plan = validation_plan(len(index),fold,"held",179)
    if arm!="fixed":
        path = root/f"{arm}_{step}.pt"
        assert digest(path)==weight_hash
        head = load_head(path)
    blocks = []
    for i in range(0,len(index),32):
        ix = np.arange(i,min(i+32,len(index)))
        if arm=="fixed":
            center = p = pool["anchor"][ix]
            y = pool["x"][ix,:,16:]
        else:
            features,center,y,scale = fields(pool,ix,plan[ix],arm)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                d,_ = head(features)
            p = center+scale*d
        e = y-p
        a = p-center
        mean = lambda v: v.flatten(1).mean(1)
        components = ((e-e.mean(2,keepdim=True)).square(),e.diff(dim=2).square(),
                      a.square(),a*(y-center))
        scores = e.square().mean((1,3,4))
        values = torch.column_stack((*map(mean,components),scores,scores.mean(1))).cpu().numpy()
        assert np.isfinite(values).all()
        frame = index.iloc[ix].copy()
        frame[["dynamic","lag1","energy","dot","lead1","lead2","lead3","lead4","mse"]] = values
        frame["arm"],frame["fold"],frame["state"],frame["step"] = arm,FAMILIES[fold],"held",step
        for col,choices in zip(("query_family","support_family","peer_family"),plan[ix].cpu().numpy().T):
            frame[col] = np.array(FAMILIES)[choices]
        blocks.append(frame)
    return pd.concat(blocks,ignore_index=True)


def main(args):
    device()
    torch.backends.cudnn.allow_tf32 = True
    aux = Families()
    pools,indexes,receipts = map(list,zip(*(build(key,aux) for key in GROUPS)))
    assert [len(i) for i in indexes]==[2199,90,372,42]
    fit_files = set.union(*(set(zip(i.domain,i.file)) for i in indexes[:2]))
    held_files = set.union(*(set(zip(i.domain,i.file)) for i in indexes[2:]))
    assert fit_files.isdisjoint(held_files)
    upstream = json.loads((args.prior/"receipt.json").read_text())
    assert [r["sha256"] for r in upstream["provenance"]]==[r["sha256"] for r in receipts]
    anchor_file = args.prior/"history"/f"history_{upstream['steps']}.pt"
    fixed_id = digest(anchor_file)
    assert fixed_id==upstream["training"]["history"]["history"]["weights"][str(upstream["steps"])]
    anchor_net = load_head(anchor_file)
    anchor_net.requires_grad_(False)
    archive_point(pools,anchor_net)
    for i,index in enumerate(indexes):
        index["panel"] = "canonical" if i%2==0 else "activity"
        if i%2==0:
            index["stratum"] = "canonical"
    step_counts = (120,300)
    draws = schedule(indexes[0],indexes[1],step_counts[-1],args.seed)
    scales = fixed_units(pools[0],indexes[0])
    units = [torch.as_tensor(i.domain.map(scales).to_numpy(),device="cuda",dtype=torch.float32)
             for i in indexes[:2]]
    output = args.out/str(args.seed)
    output.mkdir(parents=True,exist_ok=True)
    groups = {}
    for fold,name in enumerate(FAMILIES):
        root = output/name
        root.mkdir(exist_ok=True)
        groups[name] = {arm:train(root,pools[:2],fold,arm,args.seed,units,draws,step_counts) for arm in ARMS}
    data = []
    for fold,name in enumerate(FAMILIES):
        root = output/name
        for pool,index in zip(pools[2:],indexes[2:]):
            for step in step_counts:
                for arm in ("fixed",*ARMS):
                    weight = None if arm=="fixed" else groups[name][arm]["weights"][str(step)]
                    data.append(evaluate(root,pool,index,fold,arm,step,weight))
            print("scored frozen",name,index.panel.iloc[0],flush=True)
    reports(pd.concat(data,ignore_index=True),output)
    stamp = dict(code=digest(Path(__file__)),seed=args.seed,steps=list(step_counts),
                 frozen_history_weight=fixed_id,frozen_history_log=digest(args.prior/"receipt.json"),
                 provenance=[r["sha256"] for r in receipts],data_audit=audit(aux,pools[3]),
                 training=groups,fit_original_files=len(fit_files),development_original_files=len(held_files),
                 queryless_uses_no_held_query=True,original_future_used=False,native_calls=0,
                 confirmation_records_opened=0)
    (output/"receipt.json").write_text(json.dumps(stamp,indent=2)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE/"frozen")
    p.add_argument("--prior",type=Path,default=HERE/"screen"/"42")
    p.add_argument("--seed",type=int,default=42)
    main(p.parse_args())
