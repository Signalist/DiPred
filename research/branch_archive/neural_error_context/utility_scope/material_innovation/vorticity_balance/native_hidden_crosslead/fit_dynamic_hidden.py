"""Learn an orthogonal dynamic increment on a fixed fine-grid Native reference."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire_poitiers import sha_file, write
from band_geometry import lowpass
from crosslead_hidden import HiddenCrosslead, model_inputs
from data_band import MatchedWindows
from episode_data import Support
from fit_band_state import STEPS, VALIDATION
import fit_complement as fine
from fit_complement_native import lawful
from fit_hidden import derangement, read_fields, signed_rows
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive, RECORD
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP

ROOT=Path(__file__).resolve().parent
BAND=ROOT.parent/"common_observation_band"
BASE=BAND/"frequency_complement/native_diagnostic"
ARMS=("hidden_aligned","hidden_parallel","clean_fields")
SEED=42


class DynamicHidden(HiddenCrosslead):
    def __init__(self, cutoff):
        super().__init__()
        self.cutoff=cutoff

    def dynamic(self, change):
        tail=change[:,:,1:].double()
        centered=tail-tail.mean(dim=2,keepdim=True)
        return F.pad(lowpass(centered,self.cutoff).to(change.dtype),(0,0,0,0,1,0))

    def forward(self, *inputs, parallel=False, erase=False):
        point,state,dependent=super().forward(*inputs,parallel=parallel,erase=erase)
        return self.dynamic(point),state,self.dynamic(dependent)


@torch.inference_mode()
def predict(net, inputs, arm):
    return torch.cat([net(*x,parallel=arm=="hidden_parallel")[0].cpu() for x in zip(*(v.split(8) for v in inputs))])


def fit(path, inputs, arm, start, actual, order, definition, cutoff, checks):
    if (path/"receipt.json").exists():
        old=verify(path)
        assert old["definition"]==definition and old["cutoff"]==list(cutoff)
        return
    torch.manual_seed(SEED)
    net=DynamicHidden(cutoff).cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.001)
    values,validation=[],[]
    began=perf_counter()
    for step,batch in enumerate(order,1):
        correction,state,dependent=net(*(t[batch] for t in inputs),parallel=arm=="hidden_parallel")
        forecast=start[batch]+correction
        squared=(forecast-actual[batch]).square()
        optimizer.zero_grad(set_to_none=True)
        (squared.mean()/(.10**2)).backward()
        norm=nn.utils.clip_grad_norm_(net.parameters(),.8)
        state_grad=net.packet[0].weight.grad.norm()
        transition=net.transition.weight.grad.norm()
        if step==1:
            assert torch.equal(forecast,start[batch]) and state.var()>0 and net.decode[-1].weight.grad.norm()>0
        if step==2:
            assert state_grad>0 and transition>0
        optimizer.step()
        meters=(squared.mean(),squared[:,:,0].mean(),squared[:,:,:5].mean(),squared[:,:,-5:].mean(),
                correction.square().mean(),dependent.square().mean(),state.var(),norm,state_grad,transition)
        values.append([step,*torch.stack(meters).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(net.state_dict(),path/f"step{step}.pt")
        if step in VALIDATION:
            net.eval()
            for panel,anchor,cues in checks:
                vals=(anchor+predict(net,cues[arm],arm)-panel.data["y"].cpu()).square().mean((1,3,4))
                v=pd.DataFrame(vals.numpy()).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                validation.append(dict(step=step,scope=panel.scope,mse=v.mean(),early5=v.iloc[:5].mean(),
                                       late5=v.iloc[-5:].mean()))
            net.train()
    assert np.isfinite(values).all()
    names=["step","mse","first","early5","late5","energy","state_energy","state_variance","gradient",
           "encoder_gradient","transition_gradient"]
    pd.DataFrame(values,columns=names).to_csv(path/"train.csv",index=False)
    pd.DataFrame(validation).to_csv(path/"validation.csv",index=False)
    write(path/"order.json",order)
    save_receipt(path,"receipt.json",definition=definition,cutoff=list(cutoff),arm=arm,updates=len(order),
                 parameters=sum(v.numel() for v in net.parameters()),fit_and_validation_wall_s=perf_counter()-began)


def load(path, step, cutoff):
    note=read_json(path/"receipt.json")
    weight=path/f"step{step}.pt"
    assert sha_file(weight)==note["products"][weight.name] and note["cutoff"]==list(cutoff)
    model=DynamicHidden(cutoff).cuda().eval()
    model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
    return model


def run():
    torch.backends.cuda.matmul.allow_tf32=False
    data=MatchedWindows()
    archive=HiddenArchive()
    helper=Support()
    original=ROOT/"fits/mixed_42"
    out=ROOT/"dynamic_fine"
    out.mkdir(exist_ok=True)
    settings=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"DYNAMIC_PROTOCOL.md"),
                  hidden=sha_file(original/"receipt.json"),captured=sha_file(RECORD/"receipt.json"),
                  fine_direct=sha_file(BASE/"receipt.json"),seed=SEED,arms=list(ARMS),checkpoints=list(STEPS),
                  early_target_fixed=True,objective="full physical MSE; orthogonal remainder is constant")
    definition=out/"definition.json"
    if not definition.exists():
        write(definition,settings)
    assert read_json(definition)==settings
    forecast, utility, orthogonal, fits=[],[],[],{}
    for f,_ in enumerate(FOLDS):
        a,b,panels,matching,_,cutoff,*_=data.fold(f)
        m=len(a.data["rows"])
        use=matched_ids(matching,m)
        ids=(use["measured"],[i-m for i in use["numerical"]])
        folder=original/str(f)
        scales_path=folder/"scales.pt"
        assert sha_file(scales_path)==read_json(original/"receipt.json")["scales"][str(f)]
        scales=tuple(tuple(v.cuda() for v in q)
                     for q in torch.load(scales_path,map_location="cpu",weights_only=True))
        order=read_json(folder/"hidden_aligned/order.json")
        start=torch.cat((a.base()[ids[0]],b.base()[ids[1]]))
        truth=torch.cat((a.data["y"][ids[0]],b.data["y"][ids[1]]))
        source=[model_inputs(read_fields(p,archive,ix),scales) for p,ix in zip((a,b),ids)]
        fine_path=BASE/f"{f}/complement_native"
        assert sha_file(fine_path/"receipt.json")==read_json(BASE/"receipt.json")["fits"][f"{f}/complement_native"]
        fine_net=fine.load(fine_path,960,cutoff)
        held=[]
        for p in panels:
            fixed=p.base().cpu()
            fine_delta=fine.predict(fine_net,lawful(p,cutoff,helper,"complement_native"),"high_history")
            assert not fine_delta[:,:,0].any()
            assert (lowpass(fine_delta.double(),cutoff).norm()/fine_delta.double().norm())<2e-6
            anchor=fixed+fine_delta
            cues=model_inputs(read_fields(p,archive),scales)
            held.append((p,anchor,cues,fine_delta))
            records(forecast,p,f,"fixed_fine_reference",0,SEED,anchor)
        for arm in ARMS:
            tag=f"{f}/{arm}"
            path=out/tag
            path.mkdir(exist_ok=True,parents=True)
            inputs=tuple(torch.cat(v) for v in zip(*(k[arm] for k in source)))
            fit(path,inputs,arm,start,truth,order,sha_file(definition),cutoff,[p[:3] for p in held])
            fits[tag]=sha_file(path/"receipt.json")
            for step in STEPS:
                model=load(path,step,cutoff)
                for p,anchor,cues,fine_delta in held:
                    d=predict(model,cues[arm],arm)
                    assert not d[:,:,0].any()
                    assert d[:,:,1:].double().mean(2).abs().max()<5e-8
                    inner=(d.double()*fine_delta.double()).mean((1,2,3,4))
                    assert inner.abs().max()<1e-9
                    actual=p.data["y"].cpu()
                    fixed=p.base().cpu()
                    e=((actual-fixed-d).double().square()-(actual-fixed).double().square()).mean((1,2,3,4))
                    q=((actual-anchor-d).double().square()-(actual-anchor).double().square()).mean((1,2,3,4))
                    torch.testing.assert_close(e,q,rtol=1e-4,atol=1e-9)
                    point=anchor+d
                    row="common_dynamic_"+arm
                    records(forecast,p,f,row,step,SEED,point)
                    signed_rows(utility,p,row,"full_delta",f,SEED,step,point,d)
                    orthogonal.append(dict(fold=f,scope=p.scope,arm=row,checkpoint=step,
                                           inner_product=float(inner.abs().max()),
                                           preserved_tail_mean=float(d[:,:,1:].double().mean(2).abs().max()),
                                           budget_invariance=float((e-q).abs().max())))
            print("common-band dynamic correction on fine anchor",f,arm,flush=True)
    raw=with_columns(pd.DataFrame(forecast))
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not raw.duplicated(key+["lead"]).any() and raw.groupby(key).lead.nunique().eq(20).all()
    raw.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(orthogonal).to_csv(out/"orthogonal_checks.csv",index=False)
    save_receipt(out,"receipt.json",definition=sha_file(definition),fits=fits,updates=len(fits)*STEPS[-1],
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
