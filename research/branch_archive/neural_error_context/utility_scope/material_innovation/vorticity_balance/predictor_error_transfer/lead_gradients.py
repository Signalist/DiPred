"""Audit first-frame fit and direction transfer without updating a trained head."""

from fit_driven import evaluation_inputs, training_inputs

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from boundary_edges import Fold
from data_band import MatchedWindows
from episode_model import UNIT
from fit_age_probe import source_observation
from fit_aux_pair import ROOT
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import OUT as EDGE
from fit_horizon_state import save_receipt, verify
from fit_pairs import AUX, auxiliary
from fit_prefix_adaptation import OUT as FIT, PrefixCorrection, inputs
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import RECORD, HiddenArchive
from physical_fields import SCOPES
from ridge_data import FOLDS
from score_components import checked
from train_prefix import configure

ARMS = ("issued_context","direct_history")
INTERVAL = {"first":(0,1),"lead2_5":(1,5),"lead6_15":(5,15),"lead16_20":(15,20)}
OUT = ROOT/"lead_gradients"


def stats(net,features,anchor,truth,files):
    num = files.groupby(files).transform("size").to_numpy()
    w = 1/(files.nunique()*num)
    scale = torch.as_tensor(w,device=truth.device)
    params = tuple(net.parameters())
    gradients = {key:torch.zeros(sum(p.numel() for p in params),device=truth.device,dtype=torch.float64) for key in INTERVAL}
    values = dict.fromkeys(INTERVAL,0.)
    for a,b,y,weight in zip(features.split(12),anchor.split(12),truth.split(12),scale.split(12)):
        point,_,_ = net(a,b)
        squared = (point-y).square().mean((1,3,4))
        for idx,(key,(start,end)) in enumerate(INTERVAL.items()):
            value = squared[:,start:end].mean(1) @ weight.to(squared)
            g = torch.autograd.grad(value/UNIT**2,params,retain_graph=idx<len(INTERVAL)-1)
            gradients[key] += torch.cat(tuple(p.detach().flatten() for p in g)).double()
            values[key] += value.item()
    fractions = {k:(b-a)/20 for k,(a,b) in INTERVAL.items()}
    gradients["full"] = sum(fractions[k]*gradients[k] for k in INTERVAL)
    values["full"] = sum(fractions[k]*values[k] for k in INTERVAL)
    return values,gradients


def measure(scores,angles,fold,arm,step,fit,held):
    metadata = dict(fold=fold,arm=arm,checkpoint=step)
    combined = {k:.5*(fit["piv"][1][k]+fit["cfd"][1][k]) for k in fit["piv"][1]}
    directions = {m:v[1] for m,v in fit.items()}
    directions["mixed"] = combined
    for part,domain in (("source",fit),("held",held)):
        for medium,(values,grads) in domain.items():
            for lead,value in values.items():
                q = grads[lead]
                scores.append(dict(**metadata,split=part,medium=medium,segment=lead,mse=value,
                                   gradient_norm=float(q.norm())))
                for from_medium,vector in directions.items():
                    for from_lead,p in vector.items():
                        change = -(p*q).sum()/p.norm().clamp_min(1e-24)
                        angles.append(dict(**metadata,split=part,medium=medium,segment=lead,
                                           source_medium=from_medium,source_segment=from_lead,
                                           cosine=float(-change/q.norm().clamp_min(1e-24)),
                                           direction_derivative=float(change)))


def run():
    OUT.mkdir(exist_ok=True)
    reference_fit = FIT/"42"
    verify(reference_fit)
    setup = [verify(p) for p in (COVERAGE,BASIS,EXPERTS,AUX)]
    roster = checked(EDGE/"42","roster.csv.gz").query('split=="source"')
    bank,cache = MatchedWindows(),HiddenArchive()
    identity,hashes = reference_receipts()
    mix = weights()
    scores,angles = [],[]
    for fold in range(len(FOLDS)):
        local = Fold(fold,bank.fold(fold))
        item,truth,_,panels = batches(local,cache,fold,*setup[:3])
        ref = FrozenReference(fold,identity)
        aux = auxiliary(fold,setup[3])["forward"]
        fixed,meta = training_inputs(local,fold,cache,item,truth,ref.replay(item)[1],mix,aux)
        x = source_observation(local,roster[roster.fold.eq(fold)],meta)
        src = inputs(x,fixed.anchor,x.new_tensor(meta.rate.to_numpy()))
        held = {}
        for panel,query,expert in panels:
            if panel.scope not in SCOPES:
                continue
            point = expert if panel.scope==SCOPES[0] else ref.replay(query)[1]
            issued,_,rows = evaluation_inputs(panel,query,fold,point,mix,cache,aux)
            assert set(meta.input_sha256).isdisjoint(rows.input_sha256)
            obs = panel.data["x"]
            legal = inputs(obs,issued.anchor,obs.new_tensor(rows.rate.to_numpy()))
            medium = "piv" if panel.scope==SCOPES[0] else "cfd"
            held[medium] = (legal,issued.anchor,panel.data["y"],rows.file)
        for arm in ARMS:
            folder = reference_fit/str(fold)/arm
            fits = verify(folder)["products"]
            for step in (0,120,240):
                torch.manual_seed(42)
                model = PrefixCorrection().cuda().eval()
                if step:
                    p = folder/f"step{step}.pt"
                    assert sha_file(p)==fits[p.name]
                    model.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"))
                by_medium = {}
                for medium,rows in meta.groupby("medium"):
                    ids = rows.index.to_numpy()
                    by_medium[medium] = stats(model,src[arm][ids],fixed.anchor[ids],truth[ids],rows.file)
                validation = {m:stats(model,f[arm],a,y,files) for m,(f,a,y,files) in held.items()}
                measure(scores,angles,fold,arm,step,by_medium,validation)
            print(f"Fold {fold}: {arm} source gradients and held directions through checkpoints 0, 120, 240.",
                  flush=True)
    definition = OUT/"definition.json"
    write(definition,dict(code=sha_file(__file__),protocol=sha_file(ROOT/"LEAD_GRADIENT_PROTOCOL.md"),
                    data=bank.provenance,refs=hashes,issue=sha_file(RECORD/"receipt.json"),
                    prefix_fit=sha_file(reference_fit/"receipt.json"),segments=INTERVAL,checkpoints=[0,120,240]))
    table = pd.DataFrame(scores)
    table.to_csv(OUT/"mse.csv",index=False)
    report = pd.DataFrame(angles)
    report.to_csv(OUT/"direction_derivatives.csv",index=False)
    selected = report.query('segment=="first" and source_medium=="mixed" and source_segment in ("first","full")')
    summary = selected.groupby(["arm","split","medium","checkpoint","source_segment"]).agg(
        cosine=("cosine","mean"),negative_derivatives=("direction_derivative",lambda p:int((p<0).sum())))
    summary.to_csv(OUT/"first_frame_summary.csv")
    save_receipt(OUT,"receipt.json",definition=sha_file(definition),diagnostic_only=True,new_native_denoises=0,
                 new_confirmation_opened=0)
    print(summary.round(4).to_string())


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
