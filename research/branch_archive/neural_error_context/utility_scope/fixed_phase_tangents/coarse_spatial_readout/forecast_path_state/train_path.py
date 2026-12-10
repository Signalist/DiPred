"""Train four spatial forecast driver controls on matched held groups."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from coverage_data import make_fold, open_pools
from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from innovation_assay import long_rows, measures
from innovation_packets import numeric_inputs
from score_innovation_assay import files, shared_clock
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp
from spatial_model import haar
import train_coverage as ref

from path_model import MODES, PathCorrector, increments


HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
ACCESS=HERE.parent/"native_reference_access"/"results"
CREDIT=HERE.parent/"first_lead_credit"/"results"
spec=spec_from_file_location("path_score_credit",HERE.parent/"first_lead_credit"/"fit_credit.py")
assert spec is not None and spec.loader is not None
core=module_from_spec(spec)
spec.loader.exec_module(core)


def fit(packet,held,mode,draws,scale,steps,folder):
    torch.manual_seed(ref.SEED)
    net=PathCorrector(mode).cuda()
    with torch.no_grad():
        base=packet["base"][:2]
        point,delta,_=core.forward(net,packet,slice(0,2),True)
        assert torch.count_nonzero(delta)==0
        torch.testing.assert_close(base,point,rtol=0,atol=0)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.002)
    tr=[]
    ev=[dict(update=0,**core.inspect(net,held,True))]
    results={}
    fit_scores=[]
    for i,index in enumerate(draws,1):
        ix=torch.as_tensor(index,device="cuda")
        optimizer.zero_grad(set_to_none=True)
        point,delta,z=core.forward(net,packet,ix,True)
        risks=ref.risk(point-packet["target"][ix])
        (risks.mean()/scale).backward()
        norms=[ref.gradient(part) for part in (net,net.spatial,net.cell,net.control,net.drive,net.read)]
        if i==2:
            assert all(float(v)>0 for v in norms)
        data=torch.stack((ref.risk(delta).mean(),z.var(),*norms))
        assert torch.isfinite(data).all()
        tr.append([i,*ref.unpack_loss(risks).detach().cpu().tolist(),*data.detach().cpu().tolist()])
        optimizer.step()
        if i in steps or i%64==0:
            ev.append(dict(update=i,**core.inspect(net,held,True)))
        if i in steps:
            with torch.no_grad():
                results[i]=core.forward(net,held,slice(None),True)[0].cpu()
            fit_scores.append(dict(update=i,**core.inspect(net,packet,True)))
            if folder is not None:
                folder.mkdir(parents=True,exist_ok=True)
                torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},folder/f"step{i}.pt")
    if folder is not None:
        cols=["update","mse","first","early5","late5","energy","state","gradient","encoder_gradient",
              "cell_gradient","control_gradient","drive_gradient","decoder_gradient"]
        pd.DataFrame(tr,columns=cols).to_csv(folder/"train.csv",index=False)
        pd.DataFrame(ev).to_csv(folder/"held_trace.csv",index=False)
        pd.DataFrame(fit_scores).to_csv(folder/"fixed_train.csv",index=False)
        save(folder,mode=mode,updates=len(draws),seed=ref.SEED,training_windows=len(packet["base"]),
             trainable_parameters=sum(p.numel() for p in net.parameters()),scale=scale,
             new_native_denoises=0,new_confirmation_opened=0)
    return results


def summarize(raw):
    rows=[]
    q=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                 late5=raw.mse.where(raw.lead.ge(16)))
    for checkpoint,d in q.groupby("checkpoint"):
        clocks=[("full",d),*((f"rate{r}",v) for r,v in d.groupby("rate")),
                *((f"matched{r}",v) for r,v in shared_clock(d).groupby("rate"))]
        for clock,data in clocks:
            fields=("mse",) if clock.startswith("matched") else ("mse","first","early5","late5","mean_field","dynamic","lag1","lag4")
            vals=files(data,["arm"],fields)
            for metric in fields:
                u=vals[metric].unstack("arm")
                for a,b in (("native_path","history_path"),("native_path","shifted_path"),
                            ("native_path","parallel_path"),*((x,"mixed_w16") for x in MODES),
                            ("native_path","parallel"),("native_path","frozen_spatial"),
                            ("native_path","strong_state_history"),("native_path","empirical"),("native_path","fforma6")):
                    if b in u:
                        rows.append(dict(checkpoint=checkpoint,clock=clock,metric=metric,arm=a,reference=b,**boot(u[[a,b]],gain)))
    return pd.DataFrame(rows)


def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    opts=parser.parse_args()
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    helper=Support()
    data=open_pools(helper)
    inputs,metadata,_=numeric_inputs()
    assert metadata[["file","origin","rate"]].equals(data[4]["meta"][["file","origin","rate"]])
    total=[]
    for group in sorted(data[4]["meta"].group.unique()):
        pool,held,ledger,rows,indices,info=make_fold(data,helper,group)
        group=int(group)
        anchor=ref.OUT/str(group)
        source=trusted(anchor,"training_rows.csv")
        pd.testing.assert_frame_equal(pd.read_csv(anchor/"training_rows.csv"),ledger,check_dtype=False)
        slots=ref.slots(ledger,ref.STEPS)["mixed"]
        trusted(anchor,"slots_mixed.csv")
        np.testing.assert_array_equal(slots,pd.read_csv(anchor/"slots_mixed.csv",header=None).to_numpy())
        scale=float(ref.risk(pool["current"]["target"]-pool["current"]["base"]).mean())
        assert scale==source["fold_scale"]
        q=pool["mixed"]["query"]
        i=indices["held"]
        ref_scale=held["scale"]
        observed=inputs["x"][i].cuda()
        forecast=data[4]["references"]["native"][i].cuda()
        trajectory=torch.cat((observed[:,:,-1:],forecast),dim=2)
        cadence=held["query"][:,81:82]
        explicit=torch.diff(haar(trajectory/ref_scale)[:,:2],dim=2)/cadence
        torch.testing.assert_close(increments(held["query"],"native_path"),explicit,atol=0,rtol=0)
        a=increments(q,"native_path")
        b= increments(q,"history_path")
        shift=increments(q,"shifted_path")
        k=(1,2,3,4)
        torch.testing.assert_close(a.square().mean(k),shift.square().mean(k),atol=1e-8,rtol=1e-5)
        strong_history=b.square().mean(k)>1e-10
        if strong_history.any():
            torch.testing.assert_close(a.square().mean(k)[strong_history],b.square().mean(k)[strong_history],atol=1e-8,rtol=1e-5)
        if opts.smoke:
            for arm in MODES:
                fit(pool["mixed"],held,arm,slots[:6],scale,(6,),None)
            print("Real initialization, control energy and gradient smoke passed",group,flush=True)
            return
        job=OUT/str(group)
        predictions={arm:fit(pool["mixed"],held,arm,slots,scale,ref.STEPS,job/arm) for arm in MODES}
        base,y=held["base"].cpu(),held["target"].cpu()
        mask=torch.ones_like(y[:,:1])
        p=ACCESS/str(group)
        trusted(p,"leads.csv.gz")
        candidates=pd.read_csv(p/"leads.csv.gz")
        cp=CREDIT/"parallel"/str(group)
        trusted(cp,"leads.csv.gz")
        pa=pd.read_csv(cp/"leads.csv.gz")
        batches=[candidates,pa[pa.arm.eq("parallel")]]
        for step in ref.STEPS:
            for arm in MODES:
                x=predictions[arm][step]
                batches.append(long_rows(rows,ref.SEED,"forecast_path_state",arm,
                                         measures(y,x,mask,base,x-base)).assign(checkpoint=step))
        raw=pd.concat(batches,ignore_index=True)
        assert not raw.duplicated(core.KEYS+["arm"]).any()
        raw.to_csv(job/"leads.csv.gz",index=False,compression=GZIP)
        save(job,training=info,source=filestamp(anchor/"receipt.json"),ref_access=filestamp(p/"receipt.json"),
             current_identified_history_controls=int(strong_history.sum()),train_windows=len(q),
             new_native_denoises=0,new_confirmation_opened=0)
        total.append(raw)
        print("all path arms complete",group,flush=True)
    values=pd.concat(total,ignore_index=True)
    values.to_csv(OUT/"leads.csv.gz",compression=GZIP,index=False)
    table=summarize(values)
    table.to_csv(OUT/"paired.csv",index=False)
    save(OUT,run_code=filestamp(__file__),model_code=filestamp(HERE/"path_model.py"),protocol=filestamp(HERE/"PROTOCOL.md"),
         updates=len(total)*len(MODES)*ref.STEPS[-1],folds=len(total),seed=ref.SEED,
         new_native_denoises=0,new_confirmation_opened=0)
    print(table.query('checkpoint==384 and clock=="full" and metric=="mse"').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
