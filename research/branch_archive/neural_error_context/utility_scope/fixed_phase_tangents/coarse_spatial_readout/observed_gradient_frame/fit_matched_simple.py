"""Refit the canonical SimpleRes and a similar-size variant on the identical mixed draws."""

import argparse
import importlib.util
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from boundary_data import load_fold
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from flow import CHECKPOINT, PROTOCOL
from generator import draw
from run_band_fit import BAND
from run_gradient_probe import CACHE, HERE, SOURCE, TRANSFER, archive, point_scores
from stage_refinement_fields import filestamp

SIMPLE = HERE / "matched_simple"
SOURCE_MODEL = HERE.parents[6] / "DiPred-residual-20to20" / "research" / "corrector_simple_baseline" / "model.py"
STEPS = (128,384,768)
WIDTHS = {"simple_refit":8, "simple_capacity":12}


def architecture(width):
    spec = importlib.util.spec_from_file_location("canonical_simple_corrector",SOURCE_MODEL)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    model = original.SimpleCorrector()
    if width != 8:
        model.net = nn.Sequential(nn.Conv3d(4,width,3,padding=1), nn.SiLU(),
                                  nn.Conv3d(width,width,3,padding=1), nn.SiLU(),
                                  nn.Conv3d(width,2,3,padding=1))
        nn.init.zeros_(model.net[-1].weight)
        nn.init.zeros_(model.net[-1].bias)
    return model.to(device="cuda",memory_format=torch.channels_last_3d)


def normalization():
    original = json.loads(PROTOCOL.read_text())["frozen"]["packaged_checkpoint_sha256"]
    assert filestamp(CHECKPOINT) == original
    data = torch.load(CHECKPOINT,map_location="cpu",weights_only=True)["normalization"]
    return data["mean"].cuda(),data["std"].cuda()


def pack(record, norm):
    mean,std = norm
    native = record["b"].cuda()
    return (record["x"].cuda()-mean)/std,(native-mean)/std,native


@torch.inference_mode()
def forecast(model,data,scale):
    return torch.cat([(b+scale*model(h,p)).cpu()
                      for h,p,b in zip(*(z.split(4) for z in data))])


def fit(kind, data, truth, ledger, all_held, folder, checkpoints):
    torch.manual_seed(42)
    model = architecture(WIDTHS[kind])
    params = sum(x.numel() for x in model.parameters())
    assert params == (3042 if kind=="simple_refit" else 5858)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.002)
    start = perf_counter()
    original = (truth-data[2]).square().mean().item()
    scale = original**.5
    folder.mkdir(exist_ok=True,parents=True)
    logs, predictions = [], {}
    for step, draw_ids in enumerate(ledger,1):
        i = torch.as_tensor(draw_ids,device="cuda")
        h,p,b = (z[i] for z in data)
        optimizer.zero_grad(set_to_none=True)
        delta = scale*model(h,p)
        if step == 1:
            assert torch.count_nonzero(delta).item() == 0
        risk = (b+delta-truth[i]).square().mean((1,3,4))
        (risk.mean()/original).backward()
        gradients = [model.net[k].weight.grad.norm().item() for k in (0,2,4)]
        if step == 2:
            assert min(gradients)>0
        values = [step,risk.mean().item(),risk[:,0].mean().item(),risk[:,:5].mean().item(),
                  risk[:,-5:].mean().item(),delta.square().mean().item(),*gradients]
        assert np.isfinite(values).all()
        logs.append(values)
        optimizer.step()
        if step in checkpoints:
            torch.save(model.state_dict(),folder/f"step{step}.pt")
            predictions[step] = {name:forecast(model,fields,scale) for name,fields in all_held.items()}
    headers = ["step","mse","first","early5","late5","correction_energy","first_grad","middle_grad","readout_grad"]
    pd.DataFrame(logs,columns=headers).to_csv(folder/"train.csv",index=False)
    save(folder, params=params, seed=42, steps=checkpoints, update_count=len(ledger),
         input_normalization=filestamp(CHECKPOINT), residual_scale=scale, seconds=perf_counter()-start)
    return predictions


def run(steps, output):
    setup()
    torch.set_num_threads(4)
    norm = normalization()
    output.mkdir(exist_ok=True,parents=True)
    trusted(SOURCE,"files.csv")
    registration = pd.read_csv(SOURCE/"files.csv")
    note = trusted(TRANSFER,"registration.csv")
    observed = torch.load(archive(note,"packet_file","packet_sha256"),map_location="cpu",weights_only=True)
    label_file = archive(note,"targets_file","targets_sha256")
    issued = []
    for row in registration.itertuples(index=False):
        j = int(row.fold)
        source = row._asdict()
        n = torch.load(archive(source,"file","data"),map_location="cpu",weights_only=True)
        ny = torch.load(archive(source,"targets","label_sha256"),map_location="cpu",weights_only=True)
        measured,binding = load_fold(j)
        m,my,_ = measured["fitting"]
        truth = torch.cat((my,ny)).cuda()
        source = {k:torch.cat((m[k],n[k])) for k in ("x","b")}
        data = pack(source,norm)
        queries = {"measured_original":pack(measured["held"][0],norm)}
        for tag,rec in observed.items():
            k,scope = tag.split("/")
            if int(k)==j:
                queries[scope] = pack(rec,norm)
        md,nd = (draw(pd.DataFrame(a["rows"]),steps[-1],42) for a in (m,n))
        plan = [np.r_[a[:2],b[:2]+len(my)] for a,b in zip(md,nd)]
        original = BAND/"42"/str(j)
        trusted(original,"mixed_order.csv")
        np.testing.assert_array_equal(plan[:384],pd.read_csv(original/"mixed_order.csv",header=None).to_numpy())
        dest = output/str(j)
        dest.mkdir(exist_ok=True)
        pd.DataFrame(plan).to_csv(dest/"mixed_order.csv",index=False,header=False)
        fit_result = {kind:fit(kind,data,truth,plan,queries,dest/kind,steps) for kind in WIDTHS}
        path = CACHE/f"fine-band-{output.name}-{j}.pt"
        torch.save(fit_result,path)
        evidence = dict(fold=j, packet=path.name, packet_sha256=filestamp(path))
        save(dest, **evidence, measured_source=len(my), numerical_source=len(ny),
             measured_binding=binding["reference_binding"], source_receipt=filestamp(SOURCE/"receipt.json"))
        issued.append(evidence)
        print("Matching SimpleRes and capacity control issued for fold",j,flush=True)
        del data,queries,truth,ny
    # Numerical labels are used only after the fitted fields have been sealed.
    labels = torch.load(label_file,map_location="cpu",weights_only=True)
    scored = []
    for note in issued:
        j = note["fold"]
        measured,_ = load_fold(j)
        pred = torch.load(archive(note,"packet","packet_sha256"),map_location="cpu",weights_only=True)
        for arm,stages in pred.items():
            for step,forecasts in stages.items():
                for scope,field in forecasts.items():
                    if scope=="measured_original":
                        p,y,_ = measured["held"]
                        ref = p["hidden"]
                    else:
                        key=f"{j}/{scope}"
                        p,y=observed[key],labels[key]
                        ref = p["direct"]
                    row=point_scores(p,y,ref,{arm:field},scope,j).assign(checkpoint=step)
                    scored.append(row)
    data=pd.concat(scored,ignore_index=True)
    data.to_csv(output/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(output, code=filestamp(__file__), protocol=filestamp(HERE/"SIMPLE_PROTOCOL.md"),
         canonical_model=filestamp(SOURCE_MODEL), normalization=filestamp(CHECKPOINT),
         train_model_widths=WIDTHS, updates=3*len(WIDTHS)*steps[-1], new_native_denoises=0, new_confirmation_opened=0)
    print("Scored all SimpleRes lead forecasts",len(data),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--extend-to",type=int,choices=[2000])
    args = cli.parse_args()
    if args.extend_to:
        run((*STEPS,args.extend_to), HERE/"matched_simple_extended")
    else:
        run(STEPS,SIMPLE)
