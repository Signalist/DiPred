"""Train the crossed reference cells and two matched Native-access controls."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch

from cf_archive import HERE as CALIBRATION,SEEDS,read_cache
from cylinder_data import BASE,HISTORY
from fit_confidence import clock_apply,clock_weights
from fit_cylinder_state import predict,restore,schedule,verify_clock
from fit_material import set_device
from kinematics_data import digest
from motion_query import RESULTS as QUERY,legal_bank
from run_innovations import FROZEN,RUNS as PARENT_RUNS,STEPS,InputBank,frozen_point,prior_check,read_json,stats,train,write

HERE = Path(__file__).resolve().parent
OUT = HERE/"runs"
EXPOSURE_CELLS = {
    "full_target_oof_features": ("full","oof",("current","history")),
    "oof_target_full_features": ("oof","full",("current","history")),
    "history_proxy": ("full","proxy",("history",)),
    "strict_history": ("history","history",("history",)),
}
WEIGHTS = QUERY/"receipt.json"
ZERO = "zero_native_calibrated"
FROZEN_ZERO = "zero_native_motion"


def sha_tensor(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def inputs_only(bank):
    return {k:bank[k] for k in ("x","native","history_endpoint",HISTORY)}


def no_native(bank):
    return {k:bank[k] for k in ("x","history_endpoint","hindcast",HISTORY)}


@torch.no_grad()
def parts(seed):
    zero_specs = read_json(WEIGHTS)["models"]["motion_zero_native"]
    arm = "history_only"
    zmodel = restore(arm,600,QUERY/"motion_zero_native"/str(seed),
                     {"heads":{arm:zero_specs[str(seed)]}})
    output = []
    fit_weights = None
    clocks = {}
    for panel,bank,index,cache in read_cache():
        verify_clock(index,bank)
        xbank = no_native(bank)
        v_full = frozen_point(bank,index,cache,seed,False)
        v_proxy = bank[HISTORY]
        v_oof = frozen_point(bank,index,cache,seed,True) if panel=="fit" else v_full
        z = predict(zmodel,legal_bank(xbank,index,"motion_zero_native"),index,arm)
        dz = z-v_proxy
        if panel=="fit":
            fit_weights = clock_weights(dz,bank["y"]-v_proxy,index)
        assert fit_weights is not None
        vz,_ = clock_apply(fit_weights,index,v_proxy,dz)
        allowed = inputs_only(bank)
        proxy = dict(allowed,native=v_proxy)
        feature = dict(
            full=InputBank(allowed,v_full,index),
            proxy=InputBank(proxy,v_full,index),
            history=InputBank(proxy,vz,index),
        )
        if panel=="fit":
            feature["oof"] = InputBank(allowed,v_oof,index)
        else:
            clocks[panel] = prior_check(panel,bank,index,v_full,seed)
        contexts = dict(full=v_full,oof=v_oof,history=vz)
        output.append(dict(panel=panel,index=index,truth=bank["y"],inputs=feature,contexts=contexts,
                           strict_raw=z,history_only=bank[HISTORY]))
    sets=[set(p["index"].file) for p in output]
    assert len(set.union(*sets))==sum(map(len,sets)) and tuple(map(len,sets))==(28,6,9)
    return output,fit_weights,clocks


def view(part, target, conditioning):
    bank = copy.copy(part["inputs"][conditioning])
    bank.center = part["contexts"][target]
    return dict(panel=part["panel"],index=part["index"],truth=part["truth"],inputs=bank)


def controls(seed, parts, root):
    collected = []
    for p in parts[1:]:
        q = view(p,"full","full")
        base = dict([(FROZEN,p["contexts"]["full"]),(ZERO,p["contexts"]["history"]),
                     (FROZEN_ZERO,p["strict_raw"]),(HISTORY,p["history_only"])])
        for name,value in base.items():
            # Compare direction metrics relative to each control's own frozen add-back.
            frozen = view(p,"history","history") if name in (ZERO,FROZEN_ZERO,HISTORY) else q
            for r in stats(frozen,name,value,0):
                collected.append(dict(r,seed=seed))
    df=pd.DataFrame(collected)
    out=root/"controls.csv.gz"
    df.to_csv(out,index=False,compression={"method":"gzip","mtime":0})
    return digest(out)


def main(seed):
    set_device()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=True
    torch.manual_seed(seed)
    base_path=PARENT_RUNS/str(seed)
    full_path=PARENT_RUNS/f"in_fit_{seed}"
    oo,ff=(read_json(p/"lock.json") for p in (base_path,full_path))
    for field in ("seed","norm","draws","counts","old_motion_archive","frozen_methods"):
        assert oo[field]==ff[field]
    archive,weights,prior=parts(seed)
    source=archive[0]
    ids=source["index"]
    draw=schedule(ids,seed,STEPS[-1])
    root=OUT/str(seed)
    root.mkdir(exist_ok=True,parents=True)
    pd.DataFrame([dict(update=k+1,row=int(i),file=ids.file.iloc[i],rate=int(ids.rate.iloc[i]))
                  for k,a in enumerate(draw) for i in a]).to_csv(root/"fit_draws.csv",index=False)
    assert digest(root/"fit_draws.csv")==oo["draws"]
    scale={int(k):v for k,v in oo["norm"].items()}
    denom=source["contexts"]["full"].new_tensor(ids.rate.map(scale).to_numpy())
    sources={k:dict(add=sha_tensor(v), residual=sha_tensor(source["truth"]-v)) for k,v in source["contexts"].items()}
    features={k:dict(current=sha_tensor(b.current),history_message=sha_tensor(b.messages["history"]),
                      current_message=sha_tensor(b.messages["current"]),mask=sha_tensor(b.mask))
              for k,b in source["inputs"].items()}
    assert sources["full"]["residual"]!=sources["oof"]["residual"] and features["full"]!=features["oof"]
    assert len({z["mask"] for z in features.values()})==1
    lock=dict(seed=seed,code=digest(Path(__file__)),protocol=digest(HERE/"PROTOCOL.md"),
              parent_trainer=digest(CALIBRATION.parent/"aligned_innovations/run_innovations.py"),
              parent_weights={p.name:digest(p/"receipt.json") for p in (base_path,full_path)},
              upstream_archive=digest(CALIBRATION/"archive_receipt.json"),
              matched_draws=oo["draws"],normalization=oo["norm"],targets=sources,conditioning=features,
              held_full_reference={p["panel"]:sha_tensor(p["contexts"]["full"]) for p in archive[1:]},
              prior_held_mse_check=prior,strict_old_state=digest(WEIGHTS),strict_clock=weights,
              independent_confirmation_opened=0,new_native_denoises=0)
    f=root/"lock.json"
    if f.exists():
        assert read_json(f)==json.loads(json.dumps(lock))
    else:
        write(f,lock)
    receipts={}
    for cell,(target,feat,arms) in EXPOSURE_CELLS.items():
        folder=root/cell
        folder.mkdir(exist_ok=True)
        learn=view(source,target,feat)
        test = ("history","history") if cell=="strict_history" else ("full","proxy" if cell=="history_proxy" else "full")
        held=[view(q,*test) for q in archive[1:]]
        assert learn["inputs"].center is source["contexts"][target] and learn["inputs"].current is source["inputs"][feat].current
        outcomes={arm:train(arm,seed,learn,held,draw,denom,folder) for arm in arms}
        assert {r["parameters"] for r in outcomes.values()}=={14307}
        receipts[cell]={arm:digest(folder/arm/"receipt.json") for arm in arms}
        print("Verified cell",cell,"seed",seed,flush=True)
    write(root/"receipt.json",dict(freeze=digest(f),arms=receipts,controls=controls(seed,archive,root),
          new_native_denoises=0,independent_confirmation_opened=0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    main(p.parse_args().seed)
