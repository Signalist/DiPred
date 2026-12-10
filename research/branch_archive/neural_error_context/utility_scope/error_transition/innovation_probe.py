"""Test residual innovations beyond fixed persistence and a legal integrated readout."""

import json
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import paired
from episode_data import Support
from fit_modal import weights
from history_basis import native_defaults
from kinematics_data import device, digest
from local_data import load_pool
from projected_phase import report, select, slices, weighting
from readout_data import FIT, VALID
from signed_transition import ARMS, design, previous_errors, regularized, tiles, untile
from transition_probe import HERE, LABELS, construct, features, field_scores, trials


OUT = HERE/"innovation"
HEADS = ("supplied","integrated")
ARMS = tuple(k for k in ARMS if k!="motion")


def integrated(z,driver,a):
    d = design(z,driver,a).cumsum(3)
    return d-d.mean(3,keepdim=True)


def innovation(z,driver,a,prev):
    return design(z,driver,a,prev)[:,:,:,1:]


@torch.inference_mode()
def train(pools,indexes,helper):
    scale = weights(pools[0],indexes[0])
    precision={}
    for data,index,mass in zip(pools,indexes,(.6,.4)):
        factors=weighting(index,scale,mass)
        for s in slices(len(index),batch=16):
            for mode,z,driver,a,c,y in trials(data,s,helper):
                residual=y-c
                e=tiles(residual)
                p=previous_errors(residual)
                f=residual.new_tensor(factors[s]).sqrt()
                for k in ARMS:
                    targets = (("supplied",innovation(z,driver,a.get(k),p),e[:,:,:,1:]-p[:,:,:,1:]),)
                    if mode!="observed":
                        targets += (("integrated",integrated(z,driver,a.get(k)),e),)
                    for head,v,n in targets:
                        xx,xy=construct(v,n,f)
                        g,h=precision.get((head,mode,k),(0,0))
                        precision[head,mode,k]=(g+xx,h+xy)
        print("Fit persistence-offset and integrated readers",len(index),"real windows.",flush=True)
    fit = {k:torch.linalg.solve(regularized(a,.02),b).flatten().float() for k,(a,b) in precision.items()}
    return fit,scale


@torch.inference_mode()
def scores(index,data,helper,fit,existing):
    records = {(kind,mode):[] for kind,mode,_ in fit}
    for s in slices(len(index),batch=12):
        all_tags=index.iloc[s].to_dict("records")
        for mode,z,driver,a,c,y in trials(data,s,helper):
            prev=previous_errors(y-c)
            tags=[dict(t,anchor=mode) for t in all_tags]
            pc,yc=c[:,:,1:],y[:,:,1:]
            p=pc+untile(prev[:,:,:,1:])
            supplied = records["supplied",mode]
            supplied.extend(field_scores(tags,"previous",p,yc,pc,1))
            supplied.extend(field_scores(tags,"fixed",pc,yc,pc,1))
            for arm in ARMS:
                v=innovation(z,driver,a.get(arm),prev)
                q=p+untile(v@fit["supplied",mode,arm])
                supplied.extend(field_scores(tags,arm,q,yc,pc,1))
            if mode!="observed":
                out=records["integrated",mode]
                out.extend(field_scores(tags,"fixed",c,y,c))
                old = existing["/".join((mode,"free","ordered"))]
                order = z.new_tensor(old)
                v=features(mode,"free",z,driver,a["ordered"],None)
                d=untile(v@order)
                d=d-d.mean(2,keepdim=True)
                out.extend(field_scores(tags,"level_ordered",c+d,y,c))
                for arm in ARMS:
                    d=untile(integrated(z,driver,a.get(arm)) @ fit["integrated",mode,arm])
                    d=d-d.mean(2,keepdim=True)
                    assert d.isfinite().all() and float(d.mean(2).abs().max())<2e-6
                    out.extend(field_scores(tags,arm,c+d,y,c))
    return {k:pd.DataFrame(v) for k,v in records.items()}


def paired_innovations(table,root):
    keys = ["role","domain","file","rate","stratum","arm"]
    metrics = ["mse","dynamic","mean_field","lag1"] + (["lag4"] if "lag4" in table else [])
    f = table.groupby(keys)[[*metrics,"energy","dot"]].mean().reset_index()
    f.to_csv(root/"files.csv",index=False)
    contrast = []
    for (domain,stratum),block in f.groupby(["domain","stratum"]):
        for arm in ARMS:
            for ref in sorted(set(block.arm)-{arm}):
                for m in metrics:
                    p = paired(block[block.arm.isin((arm,ref))],m,"arm",arm,ref)
                    if p:
                        contrast.append(dict(domain=domain,stratum=stratum,arm=arm,reference=ref,metric=m,**p))
    pd.DataFrame(contrast).to_csv(root/"paired.csv",index=False)


def main():
    device()
    native_defaults()
    helper=Support()
    old,i,src=load_pool(FIT)
    new,j,act=select("fit")
    files = set(zip(i.domain,i.file))|set(zip(j.domain,j.file))
    fit,scale=train((old,new),(i,j),helper)
    del old,new
    earlier_path=HERE/"screen/fit_receipt.json"
    earlier=json.loads(earlier_path.read_text())["coefficients"]
    doc=dict(code=digest(Path(__file__)),base_fit=digest(earlier_path),fit_windows=[len(i),len(j)],
             coefficients={"/".join(k):v.tolist() for k,v in fit.items()},scale=scale,
             canonical_train=src,activity_issue=act["cache_sha"],panels={},new_native_calls=0,
             confirmation_opened=0,supplied_is_offline_only=True,integrated_uses_only_observation_and_issue=True)
    OUT.mkdir(exist_ok=True)
    (OUT/"fit_receipt.json").write_text(json.dumps(doc,indent=2)+"\n")
    label=dict(LABELS,level_ordered="Direct level readout")
    for panel in ("activity","canonical"):
        if panel=="activity":
            pool,index,rec=select("development")
            identity=rec["cache_sha"]
        else:
            pool,index,identity=load_pool(VALID)
            index["stratum"]="canonical"
        assert files.isdisjoint(zip(index.domain,index.file))
        panels=scores(index,pool,helper,fit,earlier)
        doc["panels"][panel]=dict(windows=len(index),cache=identity)
        for (kind,mode),table in panels.items():
            root=OUT/panel/kind/mode
            root.mkdir(parents=True,exist_ok=True)
            expected=len(index)*6*(20 if kind=="integrated" else (19 if mode!="observed" else 3))
            assert len(table)==expected
            table.to_csv(root/"physical_leads.csv.gz",index=False)
            if kind=="integrated":
                report(table,root,panel,mode,arms=ARMS,labels=label)
            else:
                paired_innovations(table,root)
        print("Scored both innovation tasks on",len(index),panel,"windows.",flush=True)
    (OUT/"receipt.json").write_text(json.dumps(doc,indent=2)+"\n")


if __name__=="__main__":
    main()
