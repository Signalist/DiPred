"""Train, seal, and score the matched rank-six correction experiment."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from calibration_data import held_archive, source
from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from local_ceiling import read_bank
from phase_basis import rms
from piv_bridge import SPLITS, common
from poitiers_refinement import old_data
from run_phase import OUT as PHASE, SEEDS
from stage_refinement_fields import filestamp, trusted_bank

from innovation_assay import exact_pairs, long_rows, measures
from innovation_packets import numeric_inputs, numeric_targets
from native_after_history import ASSAY, OUT as COMPLEMENT
from phase_removed_geometry import field
from rank_model import ARMS, EnvelopeReader
from rank_packets import measured, pack_from_seal, supervised, training


HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
STEPS=(64,192)


def card(seed,fold):
    return OUT/"fits"/str(seed)/str(fold)


def update(net, arm, pack, ids, reference=None):
    direction, observations, memory = ARMS[arm]
    u=pack["features"][direction]
    z,state=net(u[observations][ids],u["query"][ids],u["projector"][ids],pack["cap"][ids],memory)
    physical=z*pack["scale"][ids,:,None]
    loss=None
    if reference is not None:
        loss=reference[ids]+(z.square()-2*z*u["target"][ids]).sum(-1)*pack["scale"][ids].square()
    return physical,state,loss


def action(pack, arm, coeff, ids):
    q=pack["features"][ARMS[arm][0]]
    step=field(q["basis"][ids],coeff,pack["center"][ids])
    assert (rms(step)<=pack["physical_cap"][ids]+4e-8).all()
    assert (rms(step+pack["old_action"][ids])<=pack["old_cap"][ids]+5e-8).all()
    return step


def gradient(module):
    a=[p.grad.detach().square().sum() for p in module.parameters() if p.grad is not None]
    return torch.stack(a).sum().sqrt()


def slots(rows,seed,n):
    rng=np.random.default_rng(seed)
    same=[z.index.to_numpy() for _, z in rows.groupby("file")]
    draws=rng.integers(len(same),size=(n,8))
    return np.array([[rng.choice(same[i]) for i in take] for take in draws])


def summary(loss):
    return dict(mse=float(loss.mean()),first=float(loss[:,0].mean()),early5=float(loss[:,:5].mean()),
                late5=float(loss[:,-5:].mean()))


def validation(notes,net,arm,p,rows,step):
    with torch.no_grad():
        coeff,state,risk=update(net,arm,p,slice(None),p["risk0"])
        lead=pd.DataFrame(dict(file=rows.file.to_numpy(),mse=risk.mean(1).cpu().numpy()))
        notes.append(dict(update=step,original_equal_mse=float(lead.groupby("file").mse.mean().mean()),
                          correction_energy=float(coeff.square().sum(-1).mean()),state_variance=float(state.var()),
                          **summary(risk)))


def fit(arm,seed,rows,q,truth,held,held_rows,draw,schedule,path):
    torch.manual_seed(seed)
    net=EnvelopeReader().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.003)
    factor=float(q["risk0"].mean().clamp_min(1e-10))
    records,valid,models=[],[],{}
    with torch.no_grad():
        c,_,loss=update(net,arm,q,slice(None),q["risk0"])
        assert torch.count_nonzero(c)==0
        torch.testing.assert_close(loss,q["risk0"],rtol=0,atol=0)
    validation(valid,net,arm,held,held_rows,0)
    start=perf_counter()
    for step,take in enumerate(draw,1):
        ids=torch.as_tensor(take,device="cuda")
        opt.zero_grad(set_to_none=True)
        coeff,state,loss=update(net,arm,q,ids,q["risk0"])
        (loss.mean()/factor).backward()
        grad=torch.stack([gradient(net),gradient(net.encode),gradient(net.cell),gradient(net.read)]).detach().cpu()
        assert torch.isfinite(grad).all()
        if step==2:
            assert (grad>0).all(),grad
        if step in (2, schedule[-1]):
            with torch.no_grad():
                corrected=q["center"][ids]+action(q,arm,coeff.detach(),ids)
                torch.testing.assert_close(loss,rms(corrected-truth[ids]).square(),rtol=7e-6,atol=6e-9)
        stats=torch.stack([loss.mean(),loss[:,0].mean(),loss[:,:5].mean(),loss[:,-5:].mean(),
                           coeff.square().sum(-1).mean(),state.var()]).detach().cpu().tolist()
        records.append([step,*stats,*grad.tolist()])
        opt.step()
        if step in schedule or step % 24 == 0:
            validation(valid,net,arm,held,held_rows,step)
        if step in schedule:
            models[step]={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    if path is not None:
        path.mkdir(exist_ok=True,parents=True)
        pd.DataFrame(records,columns=["update","mse","first","early5","late5","correction_energy",
                    "state_variance","grad","encoder_grad","cell_grad","readout_grad"]).to_csv(path/"train.csv",index=False)
        pd.DataFrame(valid).to_csv(path/"validation.csv",index=False)
        for step,weights in models.items():
            torch.save(weights,path/f"step{step}.pt")
        count=sum(p.numel() for p in net.parameters())
        save(path,arm=arm,seed=seed,updates=len(draw),active_parameters=count,parameters=count,
             train_seconds=perf_counter()-start,source_windows=len(rows),source_files=rows.file.nunique(),
             loss="physical_MSE",fixed_risk_scale=factor,new_native_denoises=0,new_confirmation_opened=0)
    return models


@torch.no_grad()
def predict(pack,arm,models):
    """Only issued fields and strictly observed support are consumed here."""
    net=EnvelopeReader().to(pack["center"].device)
    basis=pack["features"][ARMS[arm][0]]
    result=[]
    for state in models:
        net.load_state_dict(state)
        c,_,_=update(net,arm,pack,slice(None))
        result.append(c)
    z=torch.stack(result).mean(0)
    d=action(pack,arm,z,slice(None))
    return (pack["center"]+d).cpu(),d.cpu()


def point_rows(meta,seed,scope,checkpoint,point,delta,y,base,mask=None):
    weights=torch.ones_like(y[:,:1]) if mask is None else mask[:,None].to(y)
    return pd.concat([long_rows(meta,seed,scope,arm,measures(y,f,weights,base,delta[arm]))
                      for arm,f in point.items()]).assign(checkpoint=checkpoint)


def verify_anchor(p,root,seed):
    x=pd.read_csv(root/"leads.csv.gz").query('arm=="frozen" and seed==@seed')
    y=p[p.arm.eq("frozen")]
    k=["file","origin","lead","rate","seed"]
    for _,r in y.groupby("checkpoint"):
        join=r.merge(x,on=k,validate="one_to_one")
        assert len(join)==len(x)==len(r)
        np.testing.assert_allclose(join.mse_x,join.mse_y,rtol=8e-6,atol=5e-9)


def seed_and_fold(seed, fold, dataset, cache, helper, smoke=False):
    schedule=(6,) if smoke else STEPS
    root=None if smoke else card(seed,fold)
    if root is not None:
        root.mkdir(exist_ok=True,parents=True)
    rows,y,q=training(seed,fold,dataset,helper)
    scope,meta,truth,pack,identity=measured(seed,fold,cache,helper)
    assert not set(rows.group)&set(meta.group)
    hp=supervised({**pack,"features":{k:{**u} for k,u in pack["features"].items()}},truth)
    draw=slots(rows,seed,schedule[-1])
    arms=("signed_recurrent1","signed_nonrecurrent","history_nonrecurrent") if smoke else list(ARMS)
    models={arm:fit(arm,seed,rows,q,y,hp,meta,draw,schedule,None if smoke else root/arm) for arm in arms}
    scoring=[]
    for step in schedule:
        reference=pack["center"].cpu()
        pred={"frozen":reference}
        delta={"frozen":torch.zeros_like(reference)}
        for arm in arms:
            pred[arm],delta[arm]=predict(pack,arm,[models[arm][step]])
        scoring.append(point_rows(meta[["file","group","origin","rate","boundary","input_sha256"]],seed,scope,step,
                                  pred,delta,truth.cpu(),reference))
    scored=pd.concat(scoring,ignore_index=True)
    before=COMPLEMENT/str(seed)/str(fold)
    trusted(before,"leads.csv.gz")
    verify_anchor(scored,before,seed)
    gap={k:float(u["gap"].min()) for k,u in pack["features"].items()}
    if root is not None:
        scored.to_csv(root/"leads.csv.gz",index=False,compression=GZIP)
        pd.DataFrame(draw).to_csv(root/"draws.csv",index=False,header=False)
        save(root,seed=seed,fold=fold,scope=scope,source_groups=sorted(map(int,rows.group.unique())),
             held_groups=sorted(map(int,meta.group.unique())),source_files=sorted(rows.file.unique()),
             held_files=sorted(meta.file.unique()),phase_fit=identity,anchor=filestamp(before/"receipt.json"),
             source_oof_history=True,windows=len(meta),source_windows=len(rows),minimum_gap=gap,
             **identity_state(),new_native_denoises=0,new_confirmation_opened=0)
    print(seed,fold,scope,"smoke" if smoke else "fit",gap,flush=True)


def identity_state():
    return {"scripts":{f:filestamp(HERE/f) for f in ("rank_packets.py","rank_model.py","run_rank_state.py","PROTOCOL.md")}}


def old_issued(scope,cohort_seeds,helper):
    from dataset_v5 import LOCAL

    if scope=="numeric":
        p,registry,identity=numeric_inputs()
        forecasts=p["predictions"]
        def fields(key):
            return (p["x"],forecasts["native"],forecasts["spatial_history"],forecasts["spatial_midpoint"],
                    forecasts[f"history__{key}"],forecasts[f"frozen_calibrated__{key}"])
    else:
        q,note=trusted_bank("poitiers_inputs")
        rate=np.full(len(q["rows"]),2)
        registry=pd.DataFrame(q["rows"]).assign(rate=rate)
        p=common(registry,q["raw"])
        loc=PHASE/"poitiers"
        receipt=json.loads((loc/"receipt.json").read_text())
        path=LOCAL/"fixed_blend_residual"/receipt["bank"]
        assert not receipt["target_opened"] and filestamp(path)==receipt["bank_sha256"]
        prior=torch.load(path,map_location="cpu",weights_only=True)
        identity=filestamp(loc/"receipt.json")
        def fields(key):
            b=prior[key]["fields"]
            return (p["x"],p["native"]/note["scale"],p["h"]/note["scale"],b["fixed_half"],b["phase_lead"],b["two_band_scale"])

    out={}
    references={}
    previous=read_bank(ASSAY,scope)
    for seed in cohort_seeds:
        k=str(seed)
        packet=pack_from_seal(scope,seed,fields(k),registry,helper,previous)
        saved={}
        for step in STEPS:
            saved[step]={"point":{"frozen":packet["center"].cpu()},
                         "action":{"frozen":torch.zeros_like(packet["center"].cpu())}}
            for arm in ARMS:
                weights=[]
                for j in (range(4) if scope=="numeric" else (3,)):
                    root=card(seed,j)/arm
                    name=f"step{step}.pt"
                    trusted(root,name)
                    references[f"{seed}/{j}/{arm}"]=filestamp(root/"receipt.json")
                    weights.append(torch.load(root/name,map_location="cpu",weights_only=True))
                forecast, d=predict(packet,arm,weights)
                saved[step]["point"][arm]=forecast
                saved[step]["action"][arm]=d
        out[seed]=saved
    dest=LOCAL/"fixed_blend_residual"/f'rank_six_state_{scope}_{"_".join(map(str,cohort_seeds))}.pt'
    scratch=dest.with_suffix(".part")
    torch.save(out,scratch)
    scratch.replace(dest)
    path=OUT/"transfer"/scope
    path.mkdir(exist_ok=True,parents=True)
    save(path,bank=dest.name,bank_sha=filestamp(dest),targets_opened=False,old_input=identity,
         base=filestamp(ASSAY/scope/"receipt.json"),weights=references,seeds=cohort_seeds,
         **identity_state(),new_native_denoises=0,new_confirmation_opened=0)
    print(scope,"issued",flush=True)


def old_scored(scope):
    from dataset_v5 import LOCAL

    root=OUT/"transfer"/scope
    r=json.loads((root/"receipt.json").read_text())
    bank=LOCAL/"fixed_blend_residual"/r["bank"]
    assert not r["targets_opened"] and filestamp(bank)==r["bank_sha"]
    frozen=torch.load(bank,map_location="cpu",weights_only=True)
    if scope=="numeric":
        raw,m,_=numeric_inputs()
        q,stamp=numeric_targets()
        y=q["y"]
        pair=pd.DataFrame(q["rows"])[["file","origin","rate","boundary"]]
        assert pair.equals(m[pair.columns])
        exact_pairs(m,raw["x"],y,26)
        meta=m[["file","origin","rate","group","boundary"]]
        mask=None
    else:
        raw,stamp,q=old_data(True)
        y,mask=q["y"],q["mask"]
        meta=pd.DataFrame(raw["rows"])[["file","origin","group"]].assign(rate=2,boundary=-1)
    rows=[]
    before=COMPLEMENT/scope/"score"
    trusted(before,"leads.csv.gz")
    for seed,checkpoints in frozen.items():
        p=pd.concat([point_rows(meta,seed,scope,step,u["point"],u["action"],y,u["point"]["frozen"],mask)
               for step,u in checkpoints.items()],ignore_index=True)
        verify_anchor(p,before,seed)
        rows.append(p)
    path=root/"score"
    path.mkdir(exist_ok=True)
    pd.concat(rows,ignore_index=True).to_csv(path/"leads.csv.gz",index=False,compression=GZIP)
    save(path,issued=filestamp(root/"receipt.json"),ground=stamp,new_native_denoises=0,new_confirmation_opened=0)
    print(scope,"scored",flush=True)


def run():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("smoke","measured","old_issue","old_score"))
    a.add_argument("--seeds",nargs="+",type=int,default=[42],choices=SEEDS)
    args=a.parse_args()
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    aux=Support()
    if args.stage in ("smoke","measured"):
        dataset,_,_=source()
        cache=held_archive()
        for seed in args.seeds:
            for fold in (range(1) if args.stage=="smoke" else range(len(SPLITS))):
                seed_and_fold(seed,fold,dataset,cache,aux,smoke=args.stage=="smoke")
    else:
        for scope in ("poitiers","numeric"):
            if args.stage=="old_issue":
                old_issued(scope,args.seeds,aux)
            else:
                old_scored(scope)


if __name__=="__main__":
    run()
