"""Matched neural increments orthogonal to a frozen pair of forecasts."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from analyze_alignment import paired, render
from balance_leads import real_clock, risks
from fit_anchor_factor import KEY, OUT as ANCHORS, design, issue, registry
from fit_material import REFERENCES, banks, set_device
from kinematics_data import digest
from learned_basis import field_from, tiles
from neural_frozen_archive import require
from physical_metrics import rows
from residual_neural import Corrector, assemble, batches, slice_fields

HERE=Path(__file__).resolve().parent
OUT=HERE/"records"
SEED=42
CANDIDATE="native_recurrent"
ANCHOR="fixed_midpoint"
ENDS=("history_base_history","issued_base_native")
ARMS=("native_recurrent","native_parallel","history_recurrent","displaced_recurrent")
METRICS=("mse","dynamic","mean_field","lag1","lag4","first","early5","late5","energy","dot","fluctuation","fluct_corr")


def query(arm):
    return CANDIDATE if arm=="native_parallel" else arm


def orthogonal(d,unit):
    a=tiles(d)
    c=(a*unit).sum((3,5,6),keepdim=True)
    return field_from(a-c*unit)


def check(d,u):
    r=tiles(d)
    alignment=(r*u).sum((3,5,6)).abs()
    size=r.square().sum((3,5,6)).sqrt()
    return float((alignment/size.clamp_min(1e-9)).max())


def basis(n,x):
    a=tiles(n-x)
    norm=a.square().sum((3,5,6),keepdim=True).sqrt()
    return a/norm.clamp_min(1e-12)*(norm>1e-12)


@torch.inference_mode()
def endpoints(bank,rec,archive=None):
    used={str(SEED):rec["training"][str(SEED)]}
    result=issue(bank,design(bank),used,rec["source_issued_head_weights"],archive)
    x,n=(result[f"{key}__{SEED}"] for key in ENDS)
    return x,n,(x+n)*.5,basis(n,x)


def train(arm,inputs,center,truth,axis,scale,order,out):
    torch.manual_seed(SEED)
    net=Corrector().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.0005)
    signature=hashlib.sha256()
    trace,weights=[],{}
    start=perf_counter()
    for step,i in enumerate(order,1):
        signature.update(i.astype(np.int64).tobytes())
        d,z=net(*slice_fields(inputs,i),arm)
        move=orthogonal(d,axis[i])
        point=center[i]+move
        if step==1:
            assert torch.equal(point,center[i])
        err=(point-truth[i]).square().mean((1,3,4))
        loss=(err.mean(1)/scale[i]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grade=torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
        hidden=net.state.weight_hh.grad.norm()
        output_grad=net.out.weight.grad.norm()
        if step==3:
            assert min(float(hidden),float(output_grad))>0
        opt.step()
        with torch.no_grad():
            v=torch.stack((loss,grade,hidden,output_grad,z.var(1).mean(),move.square().mean(),err.mean(),
                           err[:,0].mean(),err[:,:5].mean(),err[:,-5:].mean())).cpu().tolist()
        assert np.isfinite(v).all()
        trace.append((step,*v))
        if step in (360,720):
            filename=out/f"{arm}_{step}.pt"
            torch.save(net.state_dict(),filename)
            weights[str(step)]=digest(filename)
            print(arm,step,"physical",v[6],"seconds",round(perf_counter()-start,2),flush=True)
    headers=("update","opt_loss","gradient","state_grad","output_grad","state_variance","energy","mse","first","early5","late5")
    pd.DataFrame(trace,columns=headers).to_csv(out/f"{arm}_training.csv",index=False)
    return dict(weights=weights,draws_sha256=signature.hexdigest(),updates=len(order),
                trainable_params=sum(p.numel() for p in net.parameters()),zero_start=True,
                third_gradient=list(trace[2][3:5]),presentations=sum(map(len,order)))


@torch.inference_mode()
def evaluate(panel,out,prepared,bank,index,truth,end,co,fitted):
    x,n,center,u=end
    meta=index[list(KEY)].to_dict("records")
    evidence,diag=[],[]
    norm_error=0.
    for step in (360,720):
        ref=dict((a,bank[a]) for a in REFERENCES)
        ref.update(history_endpoint=x,native_endpoint=n,fixed_midpoint=center,validation_fit_pair=x+co*(n-x))
        for arm,p in ref.items():
            evidence.extend(dict(r,panel=panel,checkpoint=step) for r in rows(meta,arm,p,truth,center))
        increments={}
        for arm in ARMS:
            model=Corrector().cuda().eval()
            file=out/f"{arm}_{step}.pt"
            assert digest(file)==fitted[arm]["weights"][str(step)]
            model.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
            fields=prepared[query(arm)]
            pred=torch.cat([model(*(f[i:i+12] for f in fields),arm)[0] for i in range(0,len(u),12)])
            d=orthogonal(pred,u)
            ortho=check(d,u)
            assert ortho<3e-5, (panel,arm,ortho)
            norm_error=max(norm_error,ortho)
            increments[arm]=tiles(d)
            evidence.extend(dict(r,panel=panel,checkpoint=step) for r in rows(meta,arm,center+d,truth,center))
        lengths={k:v.square().sum((3,5,6),keepdim=True).sqrt() for k,v in increments.items()}
        common=torch.stack(list(lengths.values())).mean(0)*torch.stack([v>1e-12 for v in lengths.values()]).all(0)
        for arm,v in increments.items():
            d=field_from(v*common/lengths[arm].clamp_min(1e-12))
            diag.extend(dict(r,panel=panel,checkpoint=step) for r in rows(meta,arm,center+d,truth,center))
    return evidence,diag,norm_error


def all_pairs(table,by,metric):
    out=[]
    for keys,g in table.groupby(by):
        tags=dict(zip(by,keys))
        for ref in sorted(set(g.arm)-{CANDIDATE}):
            f=g[g.arm.isin((CANDIDATE,ref))]
            for m in metric:
                v=paired(f,m,"arm",CANDIDATE,ref)
                avg=f.groupby("arm")[m].mean()
                out.append(dict(tags,reference=ref,metric=m,absolute=avg[CANDIDATE],
                                reference_absolute=avg[ref],**v))
    return out


def report(out,raw,matched):
    keys=["panel","rate","checkpoint","role","domain","file","arm"]
    for raw_score,name in ((raw,"true"),(matched,"equal_energy")):
        assert not raw_score.duplicated([*KEY,"panel","checkpoint","arm","lead"]).any()
        assert raw_score.groupby([*KEY,"panel","checkpoint","arm"]).lead.size().eq(20).all()
        raw_score.to_csv(out/f"{name}_physical_leads.csv.gz",index=False)
    whole=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                     late5=raw.mse.where(raw.lead.ge(16)))
    per=whole.groupby(keys)[list(METRICS)].mean().reset_index()
    per.to_csv(out/"files.csv",index=False)
    outlist=all_pairs(per,keys[:3],METRICS[:8])
    clock=whole[(whole.rate.eq(1)&whole.lead.mod(2).eq(0))|(whole.rate.eq(2)&whole.lead.le(10))].copy()
    clock["physical_lead"]=np.where(clock.rate.eq(1),clock.lead//2,clock.lead)
    clock.to_csv(out/"exact_clock.csv.gz",index=False)
    outlist=[dict(a,test="whole") for a in outlist]+[dict(a,test="exact_common_clock") for a in
              all_pairs(clock,keys[:3],("mse",))]
    pd.DataFrame(outlist).to_csv(out/"paired.csv",index=False)
    equal=matched.groupby(keys)[["mse","energy","dot"]].mean().reset_index()
    equal.to_csv(out/"equal_energy_files.csv",index=False)
    pd.DataFrame(all_pairs(equal,keys[:3],("mse",))).to_csv(out/"equal_energy_paired.csv",index=False)
    curves=raw.groupby([*keys,"lead"]).mse.mean().groupby(level=["panel","rate","checkpoint","arm","lead"]).mean().reset_index()
    curves.to_csv(out/"curves.csv",index=False)
    labels=dict(native="Native DiPred",simple_refit="Frozen SimpleRes",fixed_midpoint="Frozen midpoint",
                native_recurrent="Orthogonal Native state",history_recurrent="Orthogonal history",
                native_parallel="Orthogonal parallel",displaced_recurrent="Orthogonal displaced Native")
    for (panel,rate),g in curves[curves.checkpoint.eq(720)].groupby(["panel","rate"]):
        render(g.pivot(index="lead",columns="arm",values="mse"),labels,out/f"{panel}_rate{rate}")


def test_selection(bank,index):
    idx=index.domain.eq("numerical_controlled_cylinder").to_numpy()
    return {k:v[idx] for k,v in bank.items()},index[idx].reset_index(drop=True)


def cal_weight(index):
    f=pd.read_csv(ANCHORS/"ordinary_blend_validation_weights.csv")
    s=f[f.right.eq(ENDS[1])].set_index("rate").right_weight
    return torch.tensor(index.rate.map(s).to_numpy(),device="cuda",dtype=torch.float32)[:,None,None,None,None]


def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    rec=json.loads((ANCHORS/"receipt.json").read_text())
    packs,index,lineage=banks()
    (fit,fi),(dev,di)=assemble(packs,index)
    dev,di=test_selection(dev,di)
    assert len(fi)==224 and len(di)==48 and set(fi.file).isdisjoint(set(di.file))
    real_clock(di,dev)
    _,_,center,u=endpoints(fit,rec)
    risk=risks(center,fit["y"],fi)
    scale=torch.tensor(risk.mean(1).reindex(fi.rate).to_numpy(),device="cuda",dtype=torch.float32)
    order=batches(fi,720,SEED)
    inp=design(fit)
    results={a:train(a,inp[query(a)],center,fit["y"],u,scale,order,OUT) for a in ARMS}
    a,ea,err1=evaluate("source_held",OUT,design(dev),dev,di,dev["y"],endpoints(dev,rec),cal_weight(di),results)
    archived,index,old,truth_path,sha=registry()
    archive_issued=endpoints(archived,rec,old)
    truth=torch.load(require(truth_path,sha),map_location="cpu",weights_only=False)
    for col in KEY:
        assert index[col].tolist()==[v[col] for v in truth["rows"]]
    assert len(index)==36 and set(index.file).isdisjoint(set(fi.file))
    assert torch.equal(truth["y"][::2,:,1::2],truth["y"][1::2,:,:10])
    b,eb,err2=evaluate("registered_replay",OUT,design(archived),archived,index,truth["y"].cuda(),
                        archive_issued,cal_weight(index),results)
    actual=pd.DataFrame(a+b)
    eq=pd.DataFrame(ea+eb)
    powers=eq.groupby(["panel","file","boundary","rate","checkpoint","arm"]).energy.mean().unstack()
    power_error=(powers.max(1)-powers.min(1))/powers.max(1).clip(lower=1e-12)
    assert power_error.max()<3e-5
    report(OUT,actual,eq)
    note=dict(code=digest(Path(__file__)),protocol=digest(HERE/"PROTOCOL.md"),
              frozen_endpoints=digest(ANCHORS/"receipt.json"),sources=lineage,training=results,
              source_train_files=fi.file.nunique(),source_held_files=di.file.nunique(),
              registered_held_files=index.file.nunique(),true_leads=len(actual),equal_energy_leads=len(eq),
              max_relative_alignment=max(err1,err2),max_relative_energy_discrepancy=float(power_error.max()),
              offline_new_native_calls=0,confirmation_opened=0)
    (OUT/"receipt.json").write_text(json.dumps(note,indent=2)+"\n")
    print("Scored",len(actual),"physical leads and",len(eq),"energy-matched direction records.",flush=True)


if __name__=="__main__":
    main()
