"""Replay all fixed matched heads on previously opened held-out geometries."""

from phase_regime_data import REFERENCES, ROOT, descriptors, mark, registered

import json

import numpy as np
import pandas as pd
import torch

from audit_coverage import OUT as COVERAGE, write
from direction_data import by_ref, subsets
from episode_data import Support
from fit_phase import GZIP, OUT as POINT, output_rows, points, save, trusted
from history_basis import XOnlyCenter, native_defaults
from kinematics_data import device, digest
from local_data import derive
from phase_corrector import PhaseHead, predict
from phase_regime_data import ARMS
from score_phase import COMPARE, KEY, pairs

OUT = ROOT/"transfer"
SCOPES = (("valid","shear_flow"),("sim_validation","numerical_controlled_cylinder"))
SEEDS = (42,7,109)


def transfer_data(role,domain,history,support):
    packet,receipt = registered(role)
    ids = subsets(packet,role)
    keep = np.asarray([p for p,k in enumerate(ids) if packet["meta"][k]["domain"]==domain])
    assert len(keep)>0
    features = derive(role,packet,ids,history,support)
    sel = ids[keep]
    meta = pd.DataFrame([packet["meta"][i] for i in sel]).assign(stratum="transfer")
    known = by_ref(packet["refs"][sel])
    vals = {k:known[k].float() for k in REFERENCES if k!="strict_history"}
    vals.update(x=packet["x"][sel].float(),y=packet["y"][sel].float(),
                strict_history=features["h"][keep].float(),error=features["observed_error"][keep].float())
    return mark(meta,vals,"development","transfer"),vals,receipt


def compare(data,out):
    vals = ["mse","dynamic","mean_field","first","early5","late5","lag1","lag4","fluct_corr"]
    seeds = data.groupby([*KEY,"arm","seed"])[vals].mean().reset_index()
    assert (seeds.groupby([*KEY,"arm"]).size()==len(SEEDS)).all()
    macro = seeds.groupby([*KEY,"arm"])[vals].mean().reset_index().assign(seed="mean_seed")
    data = pd.concat((seeds.assign(seed=seeds.seed.astype(str)),macro),ignore_index=True)
    report = []
    rng = np.random.default_rng(8442)
    for info,g in data.groupby(["domain","rate","seed"]):
        table = {name:q.groupby("file")[vals].mean() for name,q in g.groupby("arm")}
        for ref in COMPARE:
            if ref not in table:
                continue
            for metric in vals[:-1]:
                p = pairs(table["aligned"],table[ref],metric,rng)
                if p:
                    report.append(dict(zip(("domain","rate","seed"),info),arm="aligned",reference=ref,metric=metric,**p))
    result = pd.DataFrame(report)
    result.to_csv(out/"paired.csv",index=False)
    data.groupby(["domain","rate","arm","seed","file"])[vals].mean().to_csv(out/"files.csv")
    return result


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    fixed = trusted(COVERAGE,"roster.csv.gz")
    old = pd.read_csv(COVERAGE/"roster.csv.gz")
    model_receipts = {seed:digest(POINT/str(seed)/"receipt.json") for seed in SEEDS}
    write(OUT/"selection.json",dict(code=digest(ROOT/"replay_transfer.py"),protocol=digest(ROOT/"TRANSFER.md"),
          cohorts=SCOPES,models=model_receipts,anchor=fixed["anchor"],fixed_steps=480,independent_new_data=False))
    auxiliary,history = Support(),XOnlyCenter()
    outputs,inputs,identities = [],[],{}
    for role,domain in SCOPES:
        rows,data,identity = transfer_data(role,domain,history,auxiliary)
        assert set(rows.input_sha256).isdisjoint(old.input_sha256)
        assert set(rows.target_sha256).isdisjoint(old.target_sha256)
        assert set(zip(rows.domain,rows.file)).isdisjoint(zip(old.domain,old.file))
        identities[domain] = identity
        inputs.append(rows)
        x,b,n,h,e = (data[name].cuda() for name in ("x",fixed["anchor"],"native","strict_history","error"))
        feature = descriptors(x,b,n,h,e,rows.rate.to_numpy())
        truth = data["y"]
        for seed in SEEDS:
            folder = POINT/str(seed)
            definition = json.loads((folder/"definition.json").read_text())
            assert definition["anchor"]==fixed["anchor"]
            for ref in (*REFERENCES,"frozen_point"):
                point = data[fixed["anchor"] if ref=="frozen_point" else ref]
                output_rows(outputs,rows,ref,0,seed,point,truth,b.cpu())
            for arm in ARMS:
                path = folder/arm/"step480.pt"
                trusted(path.parent,path.name)
                net = PhaseHead(feature.shared.shape[1]).cuda().eval()
                net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
                point = predict(net,feature,arm).cpu()
                output_rows(outputs,rows,arm,480,seed,point,truth,b.cpu())
        print(f"{domain}: {len(rows)} original held windows reissued from the existing trace.",flush=True)
    pd.concat(inputs,ignore_index=True).to_csv(OUT/"roster.csv.gz",index=False,compression=GZIP)
    raw = pd.DataFrame(outputs)
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    result = compare(points(raw),OUT)
    save(OUT,data=identities,selection=digest(OUT/"selection.json"),new_native_denoises=0,new_confirmation_opened=0)
    print(result.query('seed=="mean_seed" and metric=="mse"')[
          ["domain","rate","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    device()
    native_defaults()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
