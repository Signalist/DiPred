"""Keep the instantaneous and recurrent contributions of each terminal expert coupled."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from fit_direction_readout import MEDIA, ROOT, sources
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_nested_ensemble import Ensemble, OUT, compose, cues, freeze_experts, nested_bank
from hidden_cache import HiddenArchive
from medium_matching import matched_ids
from prepare_nested_terminal import OUT as NESTED, groups
from prepare_prefix_direction import BANK, read_prefix
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

BUDGET = 480
POINTS = (240,480)
MODE = "ensemble_coherent"


class Coherent(Ensemble):
    def forward(self, fields, vectors, support):
        _,state,coef = super().forward(fields,vectors,support,"ensemble_raw")
        a,b,c,d = vectors.unbind(1)
        first = coef[:,:1]+coef[:,1:2]*fields[:,-2:-1,:,:1,:1]
        second = coef[:,2:3]+coef[:,3:4]*fields[:,-2:-1,:,:1,:1]
        delta = first*(a+b)+second*(c+d)+.1*coef[:,4:]
        return torch.nn.functional.pad(delta[:,:,1:],(0,0,0,0,1,0)),state,coef


@torch.inference_mode()
def serve(model,batch):
    return torch.cat([model(*batch.select(ids,"ensemble_raw"))[0] for ids in torch.arange(len(batch)).split(8)])


def train(path,batch,y,order,definition,held):
    if (path/"receipt.json").exists():
        assert verify(path)["definition"]==definition
        assert read_json(path/"order.json")==order
        return
    torch.manual_seed(42)
    model = Coherent().cuda()
    optim = torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    start = perf_counter()
    rows,valid = [],[]
    for step,ids in enumerate(order,1):
        delta,state,coef = model(*batch.select(ids,"ensemble_raw"))
        p = batch.point[ids]+delta
        error = (p-y[ids]).square()
        optim.zero_grad(set_to_none=True)
        (error.mean()/.01).backward()
        grad = nn.utils.clip_grad_norm_(model.parameters(),.8)
        enc = model.query[0].weight.grad.norm()
        guide = model.observed[0].weight.grad.norm()
        output = model.out[-1].weight.grad.norm()
        if step==1:
            assert torch.equal(p,batch.point[ids]) and output>0
        if step==2:
            assert enc>0 and guide>0 and state.var()>0
        optim.step()
        values = (error.mean(),error[:,:,:1].mean(),error[:,:,:5].mean(),error[:,:,-5:].mean(),
                  delta.square().mean(),state.var(),coef.square().mean(),grad,enc,guide,output)
        rows.append([step,*torch.stack(values).detach().cpu().tolist()])
        if step in POINTS:
            torch.save(model.state_dict(),path/f"step{step}.pt")
        if step in (120,*POINTS):
            for panel,info in held:
                risk = (info.point+serve(model,info)-panel.data["y"]).square().mean((1,3,4)).cpu().numpy()
                mean = pd.DataFrame(risk).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                valid.append([step,panel.scope,mean.mean(),mean.iloc[0],mean.iloc[:5].mean(),mean.iloc[-5:].mean()])
    assert np.isfinite(rows).all()
    names = ["step","mse","first","early5","late5","energy","state_variance","coefficient_energy",
             "gradient","query_gradient","support_gradient","output_gradient"]
    pd.DataFrame(rows,columns=names).to_csv(path/"train.csv",index=False)
    pd.DataFrame(valid,columns=["step","scope","mse","first","early5","late5"]).to_csv(path/"validation.csv",index=False)
    write(path/"order.json",order)
    save_receipt(path,"receipt.json",definition=definition,updates=len(order),parameters=sum(p.numel() for p in model.parameters()),
                 fit_s=perf_counter()-start,new_native_denoises=0,new_confirmation_opened=0)


def cancellation(rows,p,batch,fold):
    y = p.data["y"].double()
    residual = y-batch.point.double()
    m,a,n,b = batch.vectors.double().unbind(1)
    meta = p.data["rows"][["file","group","rate","boundary"]].to_dict("records")
    dims = (1,2,3,4)
    for medium,d,h in (("measured",m,a),("numerical",n,b)):
        for region in ("full","dynamic","last5"):
            if region=="dynamic":
                e,u,v = (z-z.mean(2,keepdim=True) for z in (residual,d,h))
            elif region=="last5":
                e,u,v = (z[:,:,-5:] for z in (residual,d,h))
            else:
                e,u,v = residual,d,h
            anchor = e.square().mean(dims)
            only_direct = (e-u).square().mean(dims)
            only_hidden = (e-v).square().mean(dims)
            complete = (e-u-v).square().mean(dims)
            cancellation = -(2*u*v).mean(dims)
            torch.testing.assert_close(anchor-complete,2*anchor-only_direct-only_hidden+cancellation,rtol=1e-7,atol=1e-10)
            values = torch.stack((anchor,only_direct,only_hidden,complete,cancellation,
                                  u.square().mean(dims),v.square().mean(dims)),dim=1).cpu().tolist()
            for r,(x0,x1,x2,x3,dot,d_energy,h_energy) in zip(meta,values):
                rows.append(dict(terminal_medium=medium,scope=p.scope,fold=fold,region=region,**r,
                                 anchor_mse=x0,direct_only_mse=x1,hidden_only_mse=x2,complete_mse=x3,
                                 cancellation=dot,direct_energy=d_energy,hidden_energy=h_energy))


def run():
    torch.backends.cuda.matmul.allow_tf32=False
    data, archive = MatchedWindows(), HiddenArchive()
    targets = ROOT/"coherent"/"42_480"
    targets.mkdir(exist_ok=True,parents=True)
    original = OUT/"42_480"
    identity = dict(code=sha_file(__file__),matched_ensemble=sha_file(original/"receipt.json"),
                    nested=sha_file(NESTED/"42/receipt.json"),source=data.provenance,seed=42,updates=BUDGET,
                    constraint="same coefficient on components from one frozen terminal head")
    settings = targets/"definition.json"
    if not settings.exists():
        write(settings,identity)
    assert read_json(settings)==identity
    raw, adjust, fits = [],[],{}
    for f,_ in enumerate(FOLDS):
        a,b,held,matching,table,*_ = data.fold(f)
        n = len(a.data["rows"])
        selected = matched_ids(matching,n)
        mi,ni = selected["measured"],[j-n for j in selected["numerical"]]
        _,parts = groups(matching,table)
        gathered,_ = nested_bank(42,f,(a,b),parts,(mi,ni),archive)
        pref = read_prefix(BANK/"42"/str(f)/"observed_prefix")
        train_data = compose(cues(a,pref,gathered[0],mi),cues(b,pref,gathered[1],ni))
        y = torch.cat((a.data["y"][mi],b.data["y"][ni]))
        origin = original/f"{f}/ensemble_raw"
        assert sha_file(origin/"receipt.json")==read_json(original/"receipt.json")["fits"][f"{f}/ensemble_raw"]
        order = read_json(origin/"order.json")
        full = [sources(42,f,m)[:2] for m in MEDIA]
        validation = [(p,cues(p,pref,freeze_experts(p,archive,full))) for p in held]
        for p,v in validation:
            cancellation(adjust,p,v,f)
        folder = targets/str(f)
        folder.mkdir(exist_ok=True)
        train(folder,train_data,y,order,sha_file(settings),validation)
        fits[str(f)] = sha_file(folder/"receipt.json")
        for step in POINTS:
            model = Coherent().cuda().eval()
            path = folder/f"step{step}.pt"
            assert sha_file(path)==read_json(folder/"receipt.json")["products"][path.name]
            model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            for p,v in validation:
                increment = serve(model,v)
                point = v.point+increment
                assert torch.equal(point[:,:,0],v.point[:,:,0])
                records(raw,p,f,MODE,step,42,point.cpu())
        print("coherent terminal components",f,flush=True)
    data = with_columns(pd.DataFrame(raw))
    keys = ["scope","file","boundary","rate","arm","checkpoint","seed"]
    assert not data.duplicated(keys+["lead"]).any() and data.groupby(keys).lead.nunique().eq(20).all()
    data.to_csv(targets/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(adjust).to_csv(targets/"component_cancellation.csv.gz",index=False,compression=GZIP)
    save_receipt(targets,"receipt.json",definition=sha_file(settings),fits=fits,updates=len(fits)*BUDGET,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    run()
