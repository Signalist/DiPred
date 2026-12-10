"""Score learned modal dynamics on canonical and fixed observed-transition splits."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from fit_modal import FEATURES, OUT, bases, restore, selected
from history_basis import native_defaults
from issue_panel import HERE, RESULT
from kinematics_data import device, digest
from local_data import load_pool
from modal_model import ANCHORS, ARMS
from physical_metrics import rows as physical_rows
from readout_data import VALID
from score_calibrator import METRICS
from score_directions import IDS


PREVIOUS = HERE.parent/"within_file_utility/screen/scores/physical_leads.csv.gz"
MAP = dict(zip(ANCHORS,("strong_state_history","ordinary_logit")))
GROUP = ["anchor","role","domain","file","rate","arm","stratum"]
LABELS = dict(native="Native DiPred",fixed="Frozen centre",native_temporal="Native modes, temporal",
              history_temporal="History modes, temporal",displaced_temporal="Displaced modes, temporal",
              native_amplitude="Native modes, amplitude")


@torch.inference_mode()
def evaluate(table,pool,fitted):
    basis = bases(pool)
    result = []
    for i in range(0,len(table),10):
        sl = slice(i,i+10)
        a,h,c,q,e,y = (pool[k][sl] for k in FEATURES)
        shape = {k:v[sl] for k,v in basis.items()}
        rows = table.iloc[sl].to_dict("records")
        for a_name,baseline in zip(ANCHORS,(h,c)):
            tags = [dict(info,anchor=a_name) for info in rows]
            result.extend(physical_rows(tags,"fixed",baseline,y,baseline))
        for arm,net in fitted.items():
            with torch.autocast("cuda",dtype=torch.bfloat16):
                pred,d,_ = net(a,h,c,q,e,shape)
            for a_name,b in zip(ANCHORS,(h,c)):
                tags = [dict(info,anchor=a_name) for info in rows]
                modal = d[a_name]
                addition = pred[a_name]-b
                energies = torch.stack((modal.square().mean((1,2,3,4)),
                                        (modal*(y-b)).mean((1,2,3,4)),
                                        addition.mean(2).abs().flatten(1).max(1).values),1).tolist()
                assert max(k[2] for k in energies)<2e-6
                note = [dict(info,modal_energy=en,modal_alignment=alignment,mean_drift=drift)
                        for info,(en,alignment,drift) in zip(tags,energies)]
                result.extend(physical_rows(note,arm,pred[a_name],y,b))
    out = pd.DataFrame(result)
    assert len(out)==len(table)*2*5*20
    return out


def references(data,phase):
    key = (["pair","stratum","lead"] if phase=="activity" else [*IDS,"lead"])
    answer = []
    if phase=="canonical":
        source = pd.read_csv(PREVIOUS,low_memory=False).drop(columns="seed")
        source["stratum"] = "canonical"
    else:
        source = pd.read_csv(RESULT/"physical_leads.csv.gz",low_memory=False).query("phase=='development'")
        source = pd.concat([source.assign(anchor=a) for a in ANCHORS])
    for anchor in ANCHORS:
        baseline = data[(data.arm.eq("fixed")) & data.anchor.eq(anchor)]
        prior = source[source.anchor.eq(anchor)]
        kind = MAP[anchor] if phase=="activity" else "fixed"
        check = baseline.merge(prior[prior.arm.eq(kind)][key+["mse"]],on=key,validate="one_to_one")
        assert len(check)==len(baseline)
        assert ((check.mse_x-check.mse_y).abs()<1e-9+1e-7*check.mse_y).all()
        answer.append(prior[~prior.arm.eq("fixed")])
    return pd.concat((data,*answer),ignore_index=True)


def reports(data,path):
    base = ["mse","mean_field","dynamic","lag1","lag4","fluctuation","fluct_corr"]
    stat = data.groupby(GROUP)[base].mean()
    for name,select in (("first",data.lead.eq(1)),("early5",data.lead.le(5)),("late5",data.lead.ge(16))):
        stat[name] = data[select].groupby(GROUP).mse.mean()
    table = stat.reset_index()
    table.to_csv(path/"files.csv.gz",index=False)
    identity = ["anchor","domain","stratum","arm"]
    table.groupby(["file",*identity])[[*METRICS,"fluctuation","fluct_corr"]].mean().groupby(
        level=identity).mean().to_csv(path/"absolute.csv")
    result = []
    for (anchor,domain,stratum),block in table.groupby(["anchor","domain","stratum"]):
        for arm in ARMS:
            for ref in sorted(set(block.arm)-{arm}):
                for metric in (METRICS if arm=="native_temporal" else ("mse","dynamic","lag4","late5")):
                    score = paired(block[block.arm.isin((arm,ref))],metric,"arm",arm,ref)
                    if score:
                        result.append(dict(anchor=anchor,domain=domain,stratum=stratum,arm=arm,reference=ref,
                                           metric=metric,**score))
    pd.DataFrame(result).to_csv(path/"paired.csv",index=False)
    curve = data.groupby([*GROUP,"lead"]).mse.mean()
    curve = curve.groupby(level=["anchor","domain","rate","arm","stratum","lead"]).mean().reset_index()
    curve.to_csv(path/"curves.csv",index=False)
    for (anchor,domain,rate,stratum),part in curve.groupby(["anchor","domain","rate","stratum"]):
        if domain in ("rayleigh_benard","source","numerical_cylinder"):
            t = part[part.arm.isin(LABELS)].pivot(index="lead",columns="arm",values="mse")
            assert len(t)==20 and t.notna().all().all()
            render(t,LABELS,path/f"{anchor}_{domain}_{stratum}_r{rate}")


def main(a):
    device()
    native_defaults()
    models = {k:restore(a.output,k) for k in ARMS}
    for panel in ("canonical","activity"):
        path = a.output/panel
        path.mkdir(exist_ok=True)
        if panel=="canonical":
            pool,table,identity = load_pool(VALID)
            table["stratum"] = "canonical"
        else:
            table,pool,r = selected("development")
            identity = r["cache_sha"]
        assert len(table)==(372 if panel=="canonical" else 42)
        raw = evaluate(table,pool,{k:v[0] for k,v in models.items()})
        raw.to_csv(path/"physical_leads.csv.gz",index=False)
        scores = references(raw,panel)
        reports(scores,path)
        (path/"score.json").write_text(json.dumps(dict(
            code=digest(Path(__file__)),physical_rows=len(raw),windows=len(table),input=identity,
            original_files=table.groupby(["domain","file"]).ngroups,
            weights={k:v[1]["weights"] for k,v in models.items()},new_native_calls=0,confirmations_opened=0,
        ),indent=2)+"\n")
        print("Scored",panel,len(table),"real windows with both frozen centres and all twenty leads.",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=OUT)
    main(p.parse_args())
