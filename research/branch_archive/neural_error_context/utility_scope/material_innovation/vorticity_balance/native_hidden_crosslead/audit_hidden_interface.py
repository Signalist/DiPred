"""Capture hidden tensors from the exact single Native call on two real observed histories."""

import inspect
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt
from issue_prospective_band import Forecaster,TIMES
from measured_replay import observations
from ridge_data import FOLDS
from train_prefix import configure

ROOT = Path(__file__).resolve().parent


def capture(network, issue, observed, rate):
    stages, hidden, mid = [], [], []

    def step(_,args):
        stages.append(int(args[1][0]))

    def pre_output(_,args):
        hidden.append(args[0].detach())

    def mid_output(_, __, values):
        mid.append(values.detach())

    hooks = [network.register_forward_pre_hook(step),
             network.out.register_forward_pre_hook(pre_output),
             network.mid.register_forward_hook(mid_output)]
    try:
        refs,_ = issue(observed,rate)
    finally:
        for hook in hooks:
            hook.remove()
    assert stages==TIMES and len(hidden)==len(mid)==4
    return refs["native"], torch.stack(hidden), torch.stack(mid),stages


def run():
    configure()
    reference=Forecaster()
    network=reference.spatial.engine.reference.native.native.net.net
    bank,identity=observations()
    panel=bank["measured_original"]
    group=panel["rows"]
    rows=[]
    for rate,picks in group[group.group.isin(FOLDS[0])].groupby("rate"):
        index=picks.index[:1].tolist()
        observed=panel["x"][index].cuda().contiguous()
        final,hidden,mid,steps=capture(network,reference,observed,int(rate))
        proof=panel["refs"]["native"][index].cpu()
        drift=(final-proof).square().mean().sqrt().item()
        assert drift<2e-4,drift
        tensors={"pre_output":hidden,"middle":mid}
        for label,value in tensors.items():
            assert torch.isfinite(value).all() and value.shape[1]==len(observed)
            for j,(step,field) in enumerate(zip(steps,value)):
                prior=value[j-1] if j else field
                rows.append(dict(rate=int(rate),original=picks.iloc[0].file,representation=label,denoise_step=step,
                                 hidden_channels=field.shape[1],height=field.shape[2],width=field.shape[3],
                                 rms=field.square().mean().sqrt().item(),
                                 stage_difference_rms=(field-prior).square().mean().sqrt().item(),
                                 native_cache_difference_rms=drift))
    out=ROOT/"interface"
    out.mkdir(exist_ok=True)
    table=pd.DataFrame(rows)
    table.to_csv(out/"shapes.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),network=sha_file(inspect.getfile(type(network))),
                 observation=identity,native_steps=TIMES,new_native_denoises=8,use_of_future="none",
                 new_confirmation_opened=0,physical_lead_axis_in_hidden=False)
    print(table.to_string(index=False),flush=True)


if __name__=="__main__":
    run()
