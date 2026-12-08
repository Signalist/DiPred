"""Issue source and held motion basis fields before exposing their labels."""

import sys
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from torch.autograd import forward_ad
from torch.nn import functional as F

from acquire import CACHE
from acquire_poitiers import sha_file
from audit_direction import time_derivative
from fit_horizon_state import save_receipt,verify
from fit_pairs import AUX,auxiliary
from hidden_cache import tensor_keys
from issue import Native
from issue_base_broad import NATIVE,original_issued
from issue_direction_panel import TAG,accepted
from measured_replay import observations
from prepare_broad_context import OUT as CONTEXT
from ridge_data import FOLDS
from score_components import checked
from state_data import CHECKPOINT
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"source"
sys.path.append(str(ROOT.parent/"history_transport"))
from issue_history_transport import FIRST,ISSUED as HELD_RESPONSE,derivative,history_tangents,verify_stage


def raw_reference(cue):
    recent = cue[:,:,FIRST:].flip(2)
    return F.interpolate(recent,size=cue.shape[2:],mode="trilinear",align_corners=False)


def capture_source(native,x,cue):
    save = []
    def capture(_,args,value):
        if int(args[1][0])==33:
            point,_ = forward_ad.unpack_dual(value)
            save.append(time_derivative(point)*native.std)
    handle = native.net.net.register_forward_hook(capture)
    try:
        point,jvp = derivative(native,x,cue)
    finally:
        handle.remove()
    assert len(save)==1
    return point,save[0],jvp


def load(fold, device):
    note = verify(OUT)
    child = note["folds"][str(fold)]
    file = CACHE/child["archive"]
    assert child["sha256"]==sha_file(file)
    assert note["future_target_reads"]==note["new_confirmation_opened"]==0
    return torch.load(file,map_location=device,weights_only=True)


@torch.no_grad()
def run():
    if (OUT/"receipt.json").is_file():
        for f in range(len(FOLDS)):
            load(f,"cpu")
        return
    expanded = original_issued()
    rows = checked(CONTEXT,"source_roster.csv")
    reverse,_,_ = accepted()
    fields,roster,_ = verify_stage()
    dev,evidence = observations()
    panel = dev[TAG]
    native,aux = Native(),verify(AUX)
    sizes,checks = {},[]
    OUT.mkdir(exist_ok=True)
    code = sha_file(__file__)
    for fold,held in enumerate(FOLDS):
        forward = auxiliary(fold,aux)["forward"]
        selected = rows[rows.fold.eq(fold)].reset_index(drop=True)
        assert set(selected.group).isdisjoint(held)
        source = {k:[] for k in ("probe","jvp","raw")}
        for i in range(0,len(selected),8):
            a = selected.iloc[i:i+8]
            ids = a.source_row.to_list()
            x = expanded["x"][ids].cuda().contiguous()
            assert a.observed_sha256.to_list()==tensor_keys(x)
            cue = history_tangents(x,x.new_tensor(a.rate.to_numpy()),forward)["motion_history"]
            torch.cuda.synchronize()
            start = perf_counter()
            point,probe,response = capture_source(native,x,cue)
            torch.cuda.synchronize()
            error = float((point-expanded["native"][ids].to(point)).square().mean((1,2,3,4)).sqrt().max())
            assert error < 2e-4
            checks.append(dict(fold=fold,start=i,windows=len(ids),native_rms_m_s=error,
                               milliseconds=1000*(perf_counter()-start)))
            for k,v in zip(source,(probe,response,raw_reference(cue))):
                assert v.shape==x.shape and v.isfinite().all()
                source[k].append(v.cpu())
        held_rows = roster[roster.fold.eq(fold)]
        held_past = panel["x"][held_rows.source_row.to_list()].cuda().contiguous()
        assert held_rows.past_sha256.to_list()==tensor_keys(held_past)
        held_cue = history_tangents(held_past,held_past.new_tensor(held_rows.rate.to_numpy()),forward)["motion_history"]
        _, response_rows,_ = accepted()
        index = pd.Series(response_rows.index,index=response_rows.past_sha256)
        ids = index.loc[held_rows.past_sha256].to_list()
        frozen = dict(ids=selected.source_row.to_list(),held_hash=held_rows.past_sha256.to_list(),
                      train={k:torch.cat(v) for k,v in source.items()},
                      held=dict(probe=reverse["probe"][ids],jvp=fields["motion_history"][held_rows.index],
                                raw=raw_reference(held_cue).cpu()))
        path = CACHE/f"motion-response-source-{code[:12]}-fold{fold}.pt"
        temp = path.with_suffix(".partial")
        torch.save(frozen,temp)
        temp.replace(path)
        sizes[str(fold)] = dict(archive=path.name,sha256=sha_file(path),train=len(selected),held=len(held_rows))
        print(f"Fold {fold}: issued {len(selected)} source motion responses, reused {len(held_rows)} held responses",flush=True)
    pd.DataFrame(checks).to_csv(OUT/"runtime.csv",index=False)
    save_receipt(OUT,"receipt.json",code=code,protocol=sha_file(ROOT/"PROTOCOL.md"),folds=sizes,
                 contexts=sha_file(CONTEXT/"receipt.json"),native_source=sha_file(NATIVE/"receipt.json"),
                 held_responses=sha_file(HELD_RESPONSE/"receipt.json"),aux=sha_file(AUX/"receipt.json"),
                 evidence=evidence,checkpoint=sha_file(CHECKPOINT),native_stages=[99,66,33,0],
                 new_native_denoises=4*len(rows),future_target_reads=0,new_confirmation_opened=0)


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run()
