"""Fit the correction branch at one actual cadence and evaluate held originals at both."""

from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire_poitiers import sha_file,write
from actual_transfer_model import ActualPredictorReadout
from clock_model import lagged,timed_inputs
from data_band import MatchedWindows
from episode_model import UNIT
from fit_actual_predictors import input_bundle
from fit_clock import CONDITIONED,PREVIOUS,ROOT,STEPS,clock_pack,geometry,metadata,packed
from fit_episode import strategy
from fit_fine_coverage import meld
from fit_horizon_state import save_receipt,verify
from fit_joint_risk import HISTORY_FITS,NATIVE_FITS
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import load
from fit_predictor_span import project
from fit_residual_coordinates import coefficients
from hidden_cache import HiddenArchive,RECORD,tensor_keys
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUTPUT = ROOT/"unseen_fits"
CASES = (("native_fast",1,"legacy_equivalent"),("intrinsic_fast",1,"intrinsic_clock"),
         ("native_slow",2,"legacy_equivalent"),("intrinsic_slow",2,"intrinsic_clock"))


class CadenceReadout(ActualPredictorReadout):
    def forward(self,item,i,mode):
        data = item.base.fine
        q,s,r,v,d = data.reading(i,0,"pooled_free")
        dt,advance = item.timing(i,mode)
        q = timed_inputs(q,v,dt,advance)
        x = self.query(q)
        y = self.past(s).unsqueeze(2).expand(-1,-1,x.shape[2],-1,-1)
        h = self.join(torch.cat((x,lagged(x,advance),y),dim=1))
        raw = UNIT*F.interpolate(self.readout(h),size=(20,32,64),mode="trilinear",align_corners=False)
        n = data.native[i]-data.centers[i,1]
        delta = project(raw,d,n)
        return v+delta,delta,h


@torch.inference_mode()
def forecast(model,item,mode):
    i = torch.arange(len(item),device=item.dt.device)
    return torch.cat([model(item,ix,mode)[0] for ix in i.split(8)])


def train(path,item,y,batches,training_rate,mode,identity):
    if (path/"receipt.json").is_file():
        assert verify(path)["definition"]==identity
        return
    path.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(42)
    model = CadenceReadout().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    now = perf_counter()
    traces = []
    sizes = []
    for step,full in enumerate(batches,1):
        ix = torch.as_tensor(full,device=y.device)
        i = ix[item.base.fine.data.rates[ix].eq(training_rate)]
        assert len(i)==4
        point,d,h = model(item,i,mode)
        r = (point-y[i]).square()
        opt.zero_grad(set_to_none=True)
        (r.mean()/UNIT**2).backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(),.8)
        f,g = model.query[0].weight.grad.norm(),model.readout.weight.grad.norm()
        if step==1:
            assert torch.equal(point,item.base.fine.centers[i,0]) and g>0
        if step==2:
            assert f>0
        opt.step()
        values = (r.mean(),r[:,:,0].mean(),r[:,:,:5].mean(),r[:,:,-5:].mean(),d.square().mean(),
                  h.var(),norm,f,g)
        traces.append([step,perf_counter()-now,*torch.stack(values).detach().cpu().tolist()])
        sizes.append(len(i))
        if step in STEPS:
            torch.save(model.state_dict(),path/f"step{step}.pt")
    frame = pd.DataFrame(traces,columns=("step","seconds","mse","first","early5","late5","action_energy",
                                         "state_variance","gradient","query_grad","head_grad"))
    assert np.isfinite(frame.to_numpy()).all()
    frame.to_csv(path/"train.csv",index=False)
    save_receipt(path,"receipt.json",definition=identity,updates=len(batches),training_rate=training_rate,
                 samples=sum(sizes),parameters=sum(p.numel() for p in model.parameters()),
                 new_native_denoises=0,new_confirmation_opened=0)


def restore(path,step):
    w = path/f"step{step}.pt"
    assert sha_file(w)==read_json(path/"receipt.json")["products"][w.name]
    head = CadenceReadout().cuda().eval()
    head.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
    return head


def run():
    bank,archive = MatchedWindows(),HiddenArchive()
    prior = PREVIOUS/"coverage"
    baseline = CONDITIONED/"fits"/"42"
    source,standard = verify(prior),verify(baseline)
    OUTPUT.mkdir(exist_ok=True)
    definition = OUTPUT/"definition.json"
    files = ("UNSEEN_CADENCE.md","fit_unseen_cadence.py","clock_model.py","fit_clock.py")
    info = dict(source=bank.provenance,code={q:sha_file(ROOT/q) for q in files},native=sha_file(RECORD/"receipt.json"),
                coverage=sha_file(prior/"receipt.json"),context=sha_file(baseline/"receipt.json"),seed=42,
                arms=[k for k,_,_ in CASES],steps=list(STEPS))
    if not definition.exists():
        write(definition,info)
    assert read_json(definition)==info
    rows,fits = [],{}
    for fold in range(len(FOLDS)):
        a,b,targets,match,_,cutoff,*_ = bank.fold(fold)
        base,proxy = strategy("measured",fold,42,cutoff)
        models = [load(root/str(fold)/"pair_mse",960) for root in (NATIVE_FITS,HISTORY_FITS)]
        weights = coefficients(fold)
        n = len(a.data["rows"])
        roster = matched_ids(match,n)
        i,j = roster["measured"],[k-n for k in roster["numerical"]]
        data = meld(input_bundle(a,i,archive,base,proxy,models,weights,fold),
                    input_bundle(b,j,archive,base,proxy,models,weights))
        y = torch.cat((a.data["y"][i],b.data["y"][j]))
        meta = pd.concat((metadata(a,i,"measured"),metadata(b,j,"numerical")),ignore_index=True)
        stat = baseline/f"stats_{fold}.json"
        assert sha_file(stat)==standard["products"][stat.name]
        scales = read_json(stat)
        normalization = tuple(data.past.new_tensor(scales[k]) for k in ("center","scale"))
        pack = clock_pack(geometry(data,normalization,meta))
        # Shared history in each matched cadence pair implies the same physical reference scale.
        midpoint = [float(pack.scale[data.rates==rate].median()) for rate in (1,2)]
        assert abs(midpoint[0]-midpoint[1])<1e-7
        program = prior/f"order_{fold}.json"
        assert sha_file(program)==source["products"][program.name]
        translate = {n:k for k,n in enumerate(roster["mixed"])}
        batches = [[translate[k] for k in row] for row in read_json(program)["mixed"]]
        assert len(batches)==480
        seen = set(tensor_keys(a.data["x"][i])+tensor_keys(b.data["x"][j]))
        held = []
        for pane in targets:
            assert seen.isdisjoint(tensor_keys(pane.data["x"]))
            legal = input_bundle(pane,slice(None),archive,base,proxy,models,weights)
            group = metadata(pane,slice(None),"measured" if pane.scope.startswith("measured") else "numerical")
            held.append((pane,clock_pack(packed(legal,normalization,group),midpoint=pack.reference)))
            records(rows,pane,fold,"frozen",0,42,legal.centers[:,0].cpu())
        for name,rate,mode in CASES:
            path = OUTPUT/str(fold)/name
            train(path,pack,y,batches,rate,mode,sha_file(definition))
            fits[f"{fold}/{name}"] = sha_file(path/"receipt.json")
            for step in STEPS:
                net = restore(path,step)
                for pane,valid in held:
                    value = forecast(net,valid,mode)
                    records(rows,pane,fold,name,step,42,value.cpu())
            print(f"Fold {fold} {name} held-trajectory predictions complete",flush=True)
    table = with_columns(pd.DataFrame(rows))
    keys = ["scope","file","boundary","rate","arm","seed","checkpoint"]
    assert not table.duplicated(keys+["lead"]).any() and table.groupby(keys).lead.nunique().eq(20).all()
    table.to_csv(OUTPUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    save_receipt(OUTPUT,"receipt.json",definition=sha_file(definition),fits=fits,updates=480*len(fits),
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run()
