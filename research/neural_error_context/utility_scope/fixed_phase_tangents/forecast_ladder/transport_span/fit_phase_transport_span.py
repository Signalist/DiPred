"""Fit a small physical transport decoder on source groups and lock old predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from calibration_data import held_archive, held_fold, source
from differential_data import Support
from fit_dynamic import setup
from fit_mixed_piv import base_meta
from fit_phase import GZIP, output_rows, save, trusted
from phase_basis import oracle, rms, vector, weights
from piv_bridge import SPLITS, common, loaded_bridge
from ridge_field_refinement import forecast
from refinement_net import build
from run_phase import SEEDS, locked, save_diagnostic
from stage_refinement_fields import filestamp, trusted_bank
from train_phase_state import draws, nnorm, packet, source_data
from transfer_bridge import OUT as BRIDGE

from span_model import ARMS, LINEAR, STEPS, TransportHead, bounded, field, make_actions

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
PRIOR=180
PENALTY=.03


def prep(x,p,raw,blend,helper,beta,target=None):
    """Physical matrices from three issued derivative fields, no target features."""
    base=p["base"]
    scale=p["scale"]
    cap=p["cap"]*scale.squeeze(-1)
    directions,cap=make_actions(x,p["observed"],base,raw["native"],raw["history"],blend,cap,helper,beta)
    G={k:(v.transpose(2,3)@v)/v.shape[2] for k,v in directions.items()}
    discrepancy=torch.stack([rms(raw["native"]-raw["history"]), rms(base-blend),
                             rms(base-raw["native"])],dim=-1)/scale
    width=torch.log1p(discrepancy)
    moment={}
    for a,v in G.items():
        pair=torch.stack([v[:,:,0,1],v[:,:,0,2],v[:,:,1,2]],dim=-1)
        moment[a]=torch.cat((p["instant"][:,:,:2],width,pair/cap.square().unsqueeze(-1).clamp_min(1e-18)),dim=2)
    q=dict(base=base, directions=directions,gram=G,features=moment,cap=cap)
    if target is not None:
        error=target.to(base.device)-base
        y=vector(error)
        q["rhs"]={k:((v.transpose(2,3)@y.unsqueeze(-1)).squeeze(-1))/v.shape[2] for k,v in directions.items()}
        q["mse0"]=rms(error).square()
    return q


def normal(features,w):
    a=w[:,None,None]/(w.sum()*features.shape[1])
    center=(features*a).sum((0,1),keepdim=True)
    spread=((features-center).square()*a).sum((0,1),keepdim=True).sqrt().clamp_min(.01)
    return center,spread


def point_risk(coef,G,rhs,b):
    return b+(coef*((G@coef.unsqueeze(-1)).squeeze(-1)-2*rhs)).sum(-1)


def train(p,m,y,seed,out):
    device=p["base"].device
    w=weights(m,device)
    scale=p["mse0"].mean().clamp_min(1e-12)
    all_={}
    for a in ARMS:
        torch.manual_seed(seed)
        x=p["features"][a]
        center,spread=normal(x,w)
        inp=(x-center)/spread
        net=TransportHead(inp.shape[-1]).cuda()
        optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.003)
        G=p["gram"][a]
        rhs=p["rhs"][a]
        log=[]
        models={}
        for step,ids in enumerate(draws(m,seed),start=1):
            i=torch.as_tensor(ids,device=device)
            optimizer.zero_grad(set_to_none=True)
            c=net(inp[i],G[i],p["cap"][i])
            r=point_risk(c,G[i],rhs[i],p["mse0"][i])
            (r.mean()/scale).backward()
            grad=nnorm(net)
            if step==1:
                assert torch.count_nonzero(c)==0
            if step==2:
                assert grad>0 and nnorm(net.layers[0])>0
            if step in (2,PRIOR):
                with torch.no_grad():
                    base=p["base"][i]
                    physical=rms(y[i]-base-field(p["directions"][a][i],c,base)).square()
                    torch.testing.assert_close(physical,r,rtol=2e-5,atol=4e-9)
            e=(c*(G[i]@c.unsqueeze(-1)).squeeze(-1)).sum(-1)
            log.append(dict(update=step,risk=r.mean().item(),first=r[:,0].mean().item(),
                            late5=r[:,-5:].mean().item(),energy=e.mean().item(),grad=grad))
            optimizer.step()
            if step in STEPS:
                models[step]=dict(model={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},
                                  center=center.cpu(),spread=spread.cpu())
        dest=out/a
        dest.mkdir(exist_ok=True)
        for step,v in models.items():
            torch.save(v,dest/f"step{step}.pt")
        pd.DataFrame(log).to_csv(dest/"train.csv",index=False)
        save(dest,updates=STEPS[-1],parameters=sum(v.numel() for v in net.parameters()),
             source_windows=len(m),new_native_denoises=0,new_confirmation_opened=0)
        all_[a]=models
    return all_


@torch.no_grad()
def linear(p,rows):
    k="signed_span"
    a=p["features"][k][...,:2]
    w=weights(rows,a.device)
    center,spread=normal(a,w)
    x=((a-center)/spread).double()
    x=torch.cat((torch.ones_like(x[:,:,:1]),x),dim=-1)
    m=p["gram"][k].double()
    rhs=p["rhs"][k].double()
    w=w.double()/(w.sum()*x.shape[1])
    g=torch.einsum("ntj,ntk,ntab,n->jakb",x,x,m,w).flatten(0,1).flatten(-2)
    q=torch.einsum("ntj,nta,n->ja",x,rhs,w)
    lam=PENALTY*g.diagonal().mean().clamp_min(1e-15)
    result=torch.linalg.solve(g+lam*torch.eye(g.shape[0],dtype=g.dtype,device=g.device),q.flatten())
    return dict(center=center.cpu(),spread=spread.cpu(),weight=result.reshape_as(q).float().cpu())


@torch.inference_mode()
def infer(p,models,ridge):
    b=p["base"]
    x=p["features"]["signed_span"][...,:2]
    x=(x-ridge["center"].cuda())/ridge["spread"].cuda()
    x=torch.cat((torch.ones_like(x[:,:,:1]),x),dim=2)
    coef=bounded(x@ridge["weight"].cuda(),p["gram"]["signed_span"],p["cap"])
    out={f"two_band_scale/{PRIOR}":b.cpu(),
         f"{LINEAR}/{PRIOR}":(b+field(p["directions"]["signed_span"],coef,b)).cpu()}
    net=TransportHead(p["features"]["signed_span"].shape[-1]).cuda()
    for arm,variants in models.items():
        for step,v in variants.items():
            x=(p["features"][arm]-v["center"].cuda())/v["spread"].cuda()
            net.load_state_dict(v["model"])
            u=net(x,p["gram"][arm],p["cap"])
            out[f"{arm}/{step}"]=(b+field(p["directions"][arm],u,b)).cpu()
    return out


def orthogonal(p):
    result={}
    for arm in ("signed_span","shifted_span"):
        d=p["directions"][arm]
        precise=d.double()
        eig,Q=torch.linalg.eigh((precise.transpose(2,3)@precise)/precise.shape[2])
        keep=eig>eig.amax(dim=-1,keepdim=True).clamp_min(1e-16)*1e-5
        scale=torch.where(keep,eig.clamp_min(1e-20).rsqrt(),0.)
        u=((precise@Q)*scale.unsqueeze(-2)).float()
        actual=u.square().mean(dim=2).sum(dim=-1)
        torch.testing.assert_close(actual,keep.sum(-1).float(),rtol=2e-4,atol=3e-4)
        result[arm]=u.cpu()
    return result


def oracle_values(x,base,cap,fields,meta,seed,mask=None):
    y=(x-base).cuda()
    if mask is not None:
        mask=mask.cuda()
        w=mask[:,None].to(y)
        risk=((y.square()*w).sum((1,3,4))/(2*w.sum((1,3,4)))).cpu()
    else:
        risk=rms(y).square().cpu()
    parts=[]
    for arm,span in fields.items():
        gain=oracle(span.cuda(),y,cap.cuda(),mask).cpu()
        d=meta.loc[meta.index.repeat(20)].reset_index(drop=True)
        parts.append(d.assign(seed=seed,arm=arm,lead=np.tile(np.arange(1,21),len(meta)),
                              reference=risk.reshape(-1).numpy(),oracle_mse=(risk-gain).reshape(-1).numpy()))
    return pd.concat(parts,ignore_index=True)


def on_source(seed,j,bank,fac,scalar,helper,beta):
    m,y,p=source_data(seed,j,bank,fac,scalar,helper)
    table=pd.DataFrame(bank["rows"]).reset_index().rename(columns={"index":"raw_idx"})
    k=m.merge(table[["file","group","rate","origin","raw_idx"]],on=["file","group","rate","origin"],validate="one_to_one")
    assert k.file.tolist()==m.file.tolist() and k.origin.tolist()==m.origin.tolist()
    idx=k.raw_idx.to_numpy()
    tag=f"{seed}/{j}"
    x=bank["raw"]["x"][idx].cuda()
    positions={a:bank["raw"][b][idx].cuda() for a,b in (("native","native"),("history","h"))}
    blend=(.5*(bank["specialist"][tag][idx]+bank["additive"][tag][idx])).cuda()
    return m,y,prep(x,p,positions,blend,helper,beta,y)


def run():
    from dataset_v5 import LOCAL

    setup()
    torch.set_num_threads(4)
    helper=Support()
    measured,_,_=source()
    arch=held_archive()
    old,note=trusted_bank("poitiers_inputs")
    frozen,ps=trusted_bank("poitiers_predictions")
    assert old["rows"]==frozen["rows"] and not ps["read_future"]
    scale=note["scale"]
    rate=np.full(len(old["rows"]),2)
    raw=common(pd.DataFrame(dict(rate=rate)),old["raw"])
    outputs={}
    for s in SEEDS:
        for j in range(4):
            loc=OUT/str(s)/str(j)
            loc.mkdir(exist_ok=True,parents=True)
            w,fac,scalar,identity=locked(s,j)
            a=BRIDGE/str(s)/str(j)
            note=trusted(a,"paired_leads.csv.gz")
            beta=note["scalars"]["future/signed"]
            train_,y,p=on_source(s,j,measured,fac,scalar,helper,beta)
            existing=all((loc/a/"receipt.json").is_file() for a in ARMS)
            if existing and (loc/"linear.pt").is_file():
                fitted={}
                for arm in ARMS:
                    receipt=trusted(loc/arm,"train.csv")
                    assert receipt["updates"]==STEPS[-1] and receipt["source_windows"]==len(train_)
                    fitted[arm]={}
                    for step in STEPS:
                        name=f"step{step}.pt"
                        trusted(loc/arm,name)
                        fitted[arm][step]=torch.load(loc/arm/name,map_location="cpu",weights_only=True)
                weights_=torch.load(loc/"linear.pt",map_location="cpu",weights_only=True)
            else:
                fitted=train(p,train_,y,s,loc)
                weights_=linear(p,train_)
                torch.save(weights_,loc/"linear.pt")
            scope,rows,h,truth,r=held_fold(j,s,arch)
            meta,*_=loaded_bridge(j)
            idx=np.flatnonzero(meta.panel.eq(scope)&meta.group.isin(SPLITS[j]))
            assert rows.input_sha256.tolist()==base_meta(meta.iloc[idx]).input_sha256.tolist()
            n=r["native"].cuda()
            x=arch[2]["x"][idx].cuda()
            z=packet(h,x,n,forecast(h,w)-h.mean,fac,scalar,helper)
            q=prep(x,z,dict(native=n,history=arch[2]["h"][idx].cuda()),h.mean,helper,beta)
            v=infer(q,fitted,weights_)
            result=[]
            base=q["base"].cpu()
            for arm,pnt in v.items():
                k,step=arm.split("/")
                output_rows(result,rows,k,int(step),s,pnt,truth.cpu(),base)
            t=pd.DataFrame(result)
            t.to_csv(loc/"leads.csv.gz",index=False,compression=GZIP)
            m=rows[["file","group","origin","rate","input_sha256"]]
            oracle_values(truth.cpu(),base,q["cap"].cpu(),orthogonal(q),m,s).to_csv(
                loc/"oracle.csv.gz",index=False,compression=GZIP)
            path=HERE.parent/"results"/str(s)/str(j)
            parity=pd.read_csv(path/"lead_risk.csv.gz").query('center=="calibrated" and variant=="signed"')
            check=t.query('arm=="two_band_scale"').merge(parity,on=["file","input_sha256","lead"],validate="one_to_one")
            assert len(check)==len(rows)*20
            np.testing.assert_allclose(check.mse_x,check.base_mse,rtol=7e-6,atol=4e-9)
            save(loc,scope=scope,seed=s,fold=j,training_windows=len(train_),
                 training_groups=sorted(train_.group.unique().astype(int).tolist()),held_groups=sorted(map(int,SPLITS[j])),
                 recovered_training=existing,
                 source_beta=beta,source_coefficients=filestamp(a/"receipt.json"),prior=identity,
                 code=filestamp(__file__),new_native_denoises=0,new_confirmation_opened=0)
            if j==3:
                k=str(s)
                f=frozen["fields"]
                os=build(raw["x"],raw["signed"],rate,raw["native"],old["specialist"][k]*scale,old["additive"][k]*scale)
                no=raw["native"].cuda()
                xo=raw["x"].cuda()
                ps=packet(os,xo,no,f[f"{s}/matched_ridge"].cuda()*scale-os.mean,fac,scalar,helper,units=scale)
                hs=prep(xo,ps,dict(native=no/scale,history=raw["h"].cuda()/scale),os.mean/scale,helper,beta)
                torch.testing.assert_close(hs["base"].cpu(),f[f"{s}/two_band_scale"],atol=2e-7,rtol=6e-6)
                outputs[k]=dict(values=infer(hs,fitted,weights_),basis=orthogonal(hs),cap=hs["cap"].cpu())
            print(s,j,scope,"transport span forecasts sealed",flush=True)
    dest=LOCAL/"fixed_blend_residual"/"forecast_transport_span_poitiers.pt"
    tmp=dest.with_suffix(".part")
    torch.save(outputs,tmp)
    tmp.replace(dest)
    p=OUT/"poitiers"
    p.mkdir(exist_ok=True)
    save(p,bank=dest.name,bank_sha=filestamp(dest),future_labels_used=False,
         models={str(s):filestamp(OUT/str(s)/"3"/"receipt.json") for s in SEEDS},
         new_native_denoises=0,new_confirmation_opened=0)


def score():
    from dataset_v5 import LOCAL
    from poitiers_refinement import old_data
    from score_external import measurements

    torch.set_num_threads(4)
    p=OUT/"poitiers"
    lock=json.loads((p/"receipt.json").read_text())
    bank=LOCAL/"fixed_blend_residual"/lock["bank"]
    assert not lock["future_labels_used"] and lock["bank_sha"]==filestamp(bank)
    saved=torch.load(bank,map_location="cpu",weights_only=True)
    old,identity,truth=old_data(True)
    frames,skills=[],[]
    for key,z in saved.items():
        s=int(key)
        for name,v in z["values"].items():
            arm,step=name.split("/")
            frames.extend(dict(r,checkpoint=int(step)) for r in measurements(old["rows"],arm,s,v,truth["y"],truth["mask"]))
        root=pd.DataFrame(old["rows"])[["file","group","origin"]].assign(rate=2)
        skills.append(oracle_values(truth["y"],z["values"][f"two_band_scale/{PRIOR}"],z["cap"],z["basis"],root,s,truth["mask"]))
    o=p/"score"
    o.mkdir(exist_ok=True)
    pd.DataFrame(frames).to_csv(o/"leads.csv.gz",index=False,compression=GZIP)
    pd.concat(skills,ignore_index=True).to_csv(o/"oracle.csv.gz",index=False,compression=GZIP)
    save(o,issue=filestamp(p/"receipt.json"),truth=identity,code=filestamp(__file__),
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("issue","poitiers"))
    (run if p.parse_args().phase=="issue" else score)()
