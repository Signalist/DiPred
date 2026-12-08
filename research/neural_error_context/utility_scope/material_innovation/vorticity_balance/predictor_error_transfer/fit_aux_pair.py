"""Train two matched causal auxiliaries on real observed targets."""

from fit_driven import PREVIOUS as EDGE

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from aux_pair import OrderedPrefix, observed_inputs, point_one
from boundary_edges import Fold
from data_band import MatchedWindows
from episode_model import UNIT
from fit_age_probe import source_observation
from fit_horizon_state import save_receipt, verify
from fit_pairs import AUX, auxiliary
from hidden_cache import tensor_keys
from phase_response import AGES_04, issue, prefixes
from physical_fields import KEYS, SCOPES
from prefix_model import PrefixVelocity
from probe_response import exact_observed_pairs
from ridge_data import FOLDS
from score_components import checked
from score_external import GZIP
from support_age import positions
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"aux_pair_fit"
ARMS = {"summaries":PrefixVelocity,"ordered":OrderedPrefix}
STEPS = (120,240)
SEED = 42


@torch.inference_mode()
def audit(model,field,actual_packet):
    ids,_ = positions(field.device,AGES_04,1)
    before = issue(model,actual_packet[:2])
    for j,slots in enumerate(ids):
        varying = torch.ones(field.shape[2],dtype=torch.bool,device=field.device)
        varying[slots] = False
        modified = field[:2].clone()
        modified[:,:,varying] += .31
        replay = issue(model,prefixes(modified,ids))
        torch.testing.assert_close(before[:,:,j],replay[:,:,j],rtol=0,atol=0)


def fit(folder,model_name,source,observed,df,draws,next_,identity):
    folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(SEED)
    net = ARMS[model_name]().cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0005)
    begin = perf_counter()
    report = []
    for step,slots in enumerate(draws,1):
        ids = torch.as_tensor(slots,device=source.device)
        point = point_one(net,source[ids])
        expected = observed[ids]
        index = source[ids,:,:,-1].transpose(1,2)
        train = (point-expected).square().mean()
        net.zero_grad(set_to_none=True)
        (train/UNIT**2).backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        prefix = net.encoder[0].weight.grad if model_name=="summaries" else net.encode[0].weight.grad
        head = net.readout.grad if model_name=="summaries" else net.output.weight.grad
        if step==1:
            assert torch.equal(index,point) and head.norm()>0
        if step==2:
            assert prefix.norm()>0
        opt.step()
        report.append([step,perf_counter()-begin,train.item(),(index-expected).square().mean().item(),
                       grad.item(),head.norm().item(),prefix.norm().item()])
        if step in next_:
            torch.save(net.state_dict(),folder/f"step{step}.pt")
    audit(net.eval(),df,source)
    values = pd.DataFrame(report,columns=("step","seconds","mse","persistence_mse","gradient","head_grad","prefix_grad"))
    assert np.isfinite(values.to_numpy()).all()
    values.to_csv(folder/"train.csv",index=False)
    save_receipt(folder,"receipt.json",definition=identity,arm=model_name,seed=SEED,
                 parameters=sum(a.numel() for a in net.parameters()),training_draws=len(draws),
                 windows_presented=sum(map(len,draws)),causal_mask_verified=True,new_native_denoises=0)
    return net


def load(fold,name,step=240):
    folder = OUT/str(fold)/name
    path = folder/f"step{step}.pt"
    run = verify(OUT)
    assert run["fits"][f"{fold}/{name}"]==sha_file(folder/"receipt.json")
    assert verify(folder)["products"][path.name]==sha_file(path)
    target = ARMS[name]().cuda().eval()
    target.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return target


@torch.inference_mode()
def risk(net, packet, truth, rows, name, split, checkpoint):
    prediction = issue(net,packet)
    losses = (prediction-truth).square().mean((1,3,4)).cpu().numpy()
    keys = rows[KEYS].assign(medium=rows.medium,split=split,arm=name,checkpoint=checkpoint)
    return [keys.assign(age_s=.04*age,mse=losses[:,i]) for i,age in enumerate(AGES_04)]


def run(smoke):
    out = ROOT/"aux_pair_smoke" if smoke else OUT
    out.mkdir(exist_ok=True)
    source_bank = MatchedWindows()
    old = EDGE/"42"
    sources = checked(old,"roster.csv.gz").query('split=="source"')
    draws = checked(old,"draws.csv.gz")
    cfg = out/"definition.json"
    code = ("fit_aux_pair.py","aux_pair.py","PROTOCOL.md")
    write(cfg,dict(code={p:sha_file(ROOT/p) for p in code},data=source_bank.provenance,
                   schedule=sha_file(old/"receipt.json"),archived_aux=sha_file(AUX/"receipt.json"),
                   seed=SEED,ages=list(AGES_04),step_s=.04,arms=list(ARMS),smoke=smoke))
    registered,points = {},[]
    for fold in range(1 if smoke else len(FOLDS)):
        state = Fold(fold,source_bank.fold(fold))
        _,_,panels,*_ = state.data
        meta = sources[sources.fold.eq(fold)].reset_index(drop=True)
        x = source_observation(state,meta,meta)
        rate = x.new_tensor(meta.rate.to_numpy())
        exact_observed_pairs(meta,x,rate)
        grid,packet,observed = observed_inputs(x,rate)
        ordering = draws[draws.fold.eq(fold)].sort_values(["index","level_1"]).groupby("index").slot.apply(list).tolist()
        ordering = ordering[:8 if smoke else STEPS[-1]]
        checkpoint = () if smoke else STEPS
        held = []
        if not smoke:
            for panel in panels:
                if panel.scope not in SCOPES:
                    continue
                rows = panel.data["rows"][KEYS[:-1]].reset_index(drop=True)
                rows = rows.assign(fold=fold,medium="piv" if panel.scope==SCOPES[0] else "cfd")
                observed_x = panel.data["x"]
                assert set(meta.input_sha256).isdisjoint(tensor_keys(observed_x))
                rate_ = observed_x.new_tensor(rows.rate.to_numpy())
                exact_observed_pairs(rows,observed_x,rate_)
                _,b,truth = observed_inputs(observed_x,rate_)
                held.append((b,truth,rows,"held"))
            archived = auxiliary(fold,verify(AUX))["forward"]
            for packet_,truth,rows,split in ((packet,observed,meta,"source"),*held):
                points.extend(risk(archived,packet_,truth,rows,"archived",split,0))
                persistence = (packet_[:,:,:,-1].transpose(1,2)-truth).square().mean((1,3,4)).cpu().numpy()
                points.extend(rows[KEYS].assign(medium=rows.medium,split=split,arm="persistence",checkpoint=0,
                                                age_s=.04*age,mse=persistence[:,i]) for i,age in enumerate(AGES_04))
        for name in ARMS:
            dest = out/str(fold)/name
            net = fit(dest,name,packet,observed,grid,ordering,checkpoint,sha_file(cfg))
            registered[f"{fold}/{name}"] = sha_file(dest/"receipt.json")
            for step in checkpoint:
                stage = dest/f"step{step}.pt"
                assert verify(dest)["products"][stage.name]==sha_file(stage)
                net.load_state_dict(torch.load(stage,weights_only=True,map_location="cpu"))
                for example,truth,rows,split in ((packet,observed,meta,"source"),*held):
                    points.extend(risk(net,example,truth,rows,name,split,step))
            print(f"Fold {fold}, {name}: {len(ordering)} matched observed updates.",flush=True)
    if points:
        out_raw = pd.concat(points,ignore_index=True)
        out_raw.to_csv(out/"physical_observations.csv.gz",index=False,compression=GZIP)
        keys = ["split","medium","rate","arm","checkpoint"]
        out_raw.groupby([*keys,"file"]).mse.mean().groupby(level=keys).mean().to_csv(out/"risk_summary.csv")
    save_receipt(out,"receipt.json",definition=sha_file(cfg),fits=registered,observed_only=True,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke",action="store_true")
    options = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(options.smoke)
