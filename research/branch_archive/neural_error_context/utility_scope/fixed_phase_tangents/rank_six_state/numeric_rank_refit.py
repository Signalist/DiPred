"""Cross-fit the same rank-six Native reader inside the existing numerical cohort."""

import pandas as pd
import numpy as np
import torch

from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from stage_refinement_fields import filestamp

from innovation_assay import exact_pairs
from innovation_packets import numeric_inputs, numeric_targets
from native_after_history import OUT as PRIOR
from rank_packets import pack_from_seal, supervised
from run_rank_state import HERE, OUT, STEPS, fit, point_rows, predict, slots, verify_anchor
from score_innovation_assay import files, shared_clock
from score_phase_tangents import boot, gain


DEST=OUT/"numeric_group_refit"
PEERS=("signed_recurrent1","signed_nonrecurrent","shifted_recurrent1","empty_recurrent1")
SEED=42


def take(q,ids,with_targets=True):
    packet={k:v[ids] for k,v in q.items() if isinstance(v,torch.Tensor) and (with_targets or k!="risk0")}
    packet["features"]={k:{name:value[ids] for name,value in peer.items() if with_targets or name!="target"}
                        for k,peer in q["features"].items()}
    return packet


def compare(p):
    rows=[]
    for step,x in p.groupby("checkpoint"):
        plans=[("full",x),*((f"rate{k}",v) for k,v in x.groupby("rate"))]
        plans.extend((f"matched{k}",v) for k,v in shared_clock(x).groupby("rate"))
        for style,block in plans:
            for k in ("mse","dynamic","lag1","lag4","mean_field"):
                if style.startswith("matched") and k!="mse":
                    continue
                wide=files(block,["arm"],(k,))[k].unstack("arm")
                pairs=[*((a,"frozen") for a in PEERS),*((PEERS[0],v) for v in PEERS[1:]),
                       (PEERS[0],"measured_signed_recurrent1"),("measured_signed_recurrent1","frozen")]
                for a,b in pairs:
                    rows.append(dict(checkpoint=step,clock=style,arm=a,reference=b,metric=k,**boot(wide[[a,b]],gain)))
    return pd.DataFrame(rows)


def run():
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    raw,m,meta=numeric_inputs()
    old=m[["file","origin","rate","group","boundary"]]
    b=raw["predictions"]
    tag=str(SEED)
    fields=(raw["x"],b["native"],b["spatial_history"],b["spatial_midpoint"],b[f"history__{tag}"],b[f"frozen_calibrated__{tag}"])
    packet=pack_from_seal("numeric",SEED,fields,m,Support())
    labels,identity=numeric_targets()
    assert pd.DataFrame(labels["rows"])[old.columns].equals(old)
    y=labels["y"].cuda()
    exact_pairs(m,raw["x"],y,26)
    supervised(packet,y)
    tables=[]
    for g,h in m.groupby("group"):
        held=h.index.to_numpy()
        rest=np.flatnonzero(m.group.ne(g).to_numpy())
        source=m.iloc[rest].reset_index(drop=True)
        assert not set(source.file)&set(h.file)
        q=take(packet,rest)
        held_packet=take(packet,held)
        predict_packet=take(packet,held,with_targets=False)
        draw=slots(source,SEED,STEPS[-1])
        dest=DEST/str(int(g))
        dest.mkdir(exist_ok=True,parents=True)
        model={arm:fit(arm,SEED,source,q,y[rest],held_packet,m.iloc[held],draw,STEPS,dest/arm) for arm in PEERS}
        pieces=[]
        for step in STEPS:
            center=predict_packet["center"].cpu()
            point={"frozen":center}
            action={"frozen":torch.zeros_like(center)}
            for arm in PEERS:
                point[arm],action[arm]=predict(predict_packet,arm,[model[arm][step]])
            pieces.append(point_rows(old.iloc[held],SEED,"numeric_local",step,point,action,y[held].cpu(),center))
        a=pd.concat(pieces,ignore_index=True)
        a.to_csv(dest/"leads.csv.gz",index=False,compression=GZIP)
        save(dest,seed=SEED,held_group=int(g),training_groups=sorted(map(int,source.group.unique())),
             held_windows=len(held),training_windows=len(rest),code=filestamp(__file__),
             new_native_denoises=0,new_confirmation_opened=0)
        tables.append(a)
        print("numeric group left out",g,flush=True)
    scored=pd.concat(tables,ignore_index=True)
    verify_anchor(scored,PRIOR/"numeric"/"score",SEED)
    ref=OUT/"transfer"/"numeric"/"score"
    trusted(ref,"leads.csv.gz")
    zero=pd.read_csv(ref/"leads.csv.gz").query('arm=="signed_recurrent1"').assign(arm="measured_signed_recurrent1")
    all_=pd.concat([scored,zero],ignore_index=True)
    results=compare(all_)
    results.to_csv(DEST/"paired.csv",index=False)
    save(DEST,code=filestamp(__file__),protocol=filestamp(HERE/"NUMERIC_PROTOCOL.md"),
         architecture_source=filestamp(HERE/"rank_model.py"),reference=filestamp(ref/"receipt.json"),inputs=meta,
         target=identity,used_development_labels=True,new_native_denoises=0,new_confirmation_opened=0)
    shown=results.query('clock=="full" and metric=="mse"')
    print(shown.round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
