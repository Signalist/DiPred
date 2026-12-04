"""Freeze the fitted systems, then score the common physical prediction caches."""
import argparse
import numpy as np
import pandas as pd
import torch
from research.dy_state.common import dataset
from research.dy_residual.data import digest,read_json,save_json
from research.residual_mechanism.score import Writer,metric
from research.residual_mechanism.panels import CACHE as PREVIOUS_CACHE
from research.residual_mechanism.train import model as direct
from .train import CFG,OUT,PRIOR,HERE,DEVICE,setup
from .model import Response
from .observer import defects
from .panels import CACHE

BASELINES=[kind+"-"+loss for kind in ("SimpleRes","Wide") for loss in ("physical","standard")]
ROLES={"cross":["fit","selection","assessment","cross22","foil","fresh"],"same":["fit","selection","assessment"]}


def manifest():
    lock={"code":{k:digest(HERE/k) for k in ("protocol.json","train.py","model.py","observer.py","panels.py","score.py","screen.py","rollout.py","predict.py")},
          "registration":digest(OUT/"registration.json"),"weights":{}}
    for proto in ROLES:
        for seed in CFG["seeds"]:
            for folder,arms in ((OUT,CFG["arms"]),(PRIOR,BASELINES)):
                sub=folder/proto/str(seed)
                rec=read_json(sub/"training.json")
                for arm in arms:
                    r=rec["methods"][arm]
                    for suffix,key in (("","sha256" if folder==OUT else "selected_sha256"),("-final","final_sha256")):
                        path=sub/(arm+suffix+".pt")
                        assert digest(path)==r[key]
                        lock["weights"][str(path.relative_to(HERE.parent))]=r[key]
                lock["weights"][str((sub/"training.json").relative_to(HERE.parent))]=digest(sub/"training.json")
    return lock


def check_lock():
    assert read_json(OUT/"freeze.json")==manifest()


def data(proto,role):
    if role not in ("foil","fresh","cross22"):
        return dataset(proto,role)
    folder,cache=(OUT,CACHE) if role=="fresh" else (PRIOR,PREVIOUS_CACHE)
    path=cache/(role+".pt")
    r=read_json(folder/(role+"-cache.json"))
    assert digest(path)==r["sha256"]
    return torch.load(path,map_location="cpu"),r["cases"]


def network(proto,seed,arm):
    folder=PRIOR if arm in BASELINES else OUT
    if arm in BASELINES:
        net=direct(arm.split("-")[0])
    else:
        mode,_,head=CFG["arms"][arm]
        net=Response(mode,head).to(DEVICE)
    net.load_state_dict(torch.load(folder/proto/str(seed)/(arm+".pt"),map_location=DEVICE))
    return net.eval()


@torch.inference_mode()
def evaluate(proto,role):
    block,cases=data(proto,role)
    writer=Writer(OUT/proto/(role+"-raw.csv.gz"))
    diagnostics=[]
    nets={s:{a:network(proto,s,a) for a in list(CFG["arms"])+BASELINES} for s in CFG["seeds"]}
    for i in range(0,len(cases),4):
        sl=slice(i,i+4)
        h,b,y=[x[sl].to(DEVICE) for x in block]
        cc=cases[sl]
        e=y.double()-b.double()
        dd={mode:defects(h.double(),b.double(),mode).to(b) for mode in ("matched","mispaired","spatial-swap")}
        h0=h[:,:,-1:].expand_as(b).contiguous()
        d0=defects(h.double(),h0.double()).to(b)
        initial=metric(e,torch.zeros_like(b))
        writer.add("Native",0,cc,initial)
        de=torch.diff(e,dim=2,prepend=torch.zeros_like(e[:,:,:1]))
        for mode,d in dd.items():
            history=defects(h[:,:,:10].double(),h[:,:,10:].double(),mode)
            inc=h[:,:,10:].double()-h[:,:,9:-1].double()
            stats={"inc_energy":de.square(),"dot":d.double()*de,"defect_energy":d.double().square(),
                   "residual_energy":e.square(),"hist_before":inc.square(),"hist_after":history.square()}
            summaries={k:v.mean((1,2,3,4)).tolist() for k,v in stats.items()}
            for j,c in enumerate(cc):
                diagnostics.append(dict(file=c["file"],start=c["start"],mode=mode,**{k:v[j] for k,v in summaries.items()}))
        for seed,models in nets.items():
            updates={}
            for arm,net in models.items():
                if arm in BASELINES:
                    delta=net(h,b)
                else:
                    dr,reply=net.components(h,b,dd[net.mode])
                    delta=dr+reply
                    if i==0 and seed==42:
                        torch.testing.assert_close(delta,net(h,b))
                    if arm=="Response-physical":
                        dr0,r0=net.components(h,h0,d0)
                        for label,change in {"direct-only":dr,"response-only":reply,"spatial-swap":dr+net.response(dd["spatial-swap"]),
                             "mispaired-input":dr+net.response(dd["mispaired"]),"persistence-input":dr0+r0,
                             "persistence-forecast":h0.double()-b.double()+dr0+r0}.items():
                            writer.add(label,seed,cc,metric(e,change))
                        if role=="selection" and i==0 and seed==42:
                            fields=dict(error=e,defect=dd["matched"],new_error=de,response=reply,correction=delta,base=b)
                            np.savez_compressed(OUT/proto/"field.npz",trajectory=cc[0]["file"],start=cc[0]["start"],
                                **{k:v[0,0,9].cpu().numpy() for k,v in fields.items()})
                updates[arm]=delta
                writer.add(arm,seed,cc,metric(e,delta))
            direct_only=models["Response-physical"].direct(h,b).double()
            compare={"trained-direct":updates["SimpleRes-physical"].double(),"own-direct":direct_only}
            for label,prev in compare.items():
                writer.add("increment-from-"+label,seed,cc,metric(e-prev,updates["Response-physical"].double()-prev))
    writer.close()
    pd.DataFrame(diagnostics).to_csv(OUT/proto/(role+"-diagnostics.csv"),index=False)
    print(proto,role,len(cc), "last batch;",len(cases),"windows",flush=True)


if __name__=="__main__":
    import sys
    setup()
    if sys.argv[1]=="freeze":
        if (OUT/"freeze.json").exists():
            check_lock()
        else:
            save_json(OUT/"freeze.json",manifest())
    else:
        check_lock()
        for proto,roles in ROLES.items():
            for role in roles:
                evaluate(proto,role)
