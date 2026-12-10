"""Replicate a free residual on the same calibrated motion and matched baselines."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from audit_deformation import anomaly
from calibrated_centers import ROLES,STATE,STATE_CACHE,TRANSFER,calibrated_panels
from deformation_data import RAW_TRANSFER,ROOT
from fit_calibrated_deformation import OUT as FIRST,Head,choose,schedule
from fit_coverage import STEPS,records
from prepare_coverage import key
from ridge_data import SCALE
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUT=ROOT/"free_fit"
SPEC=ROOT/"free_definition.json"
SEEDS=(42,7,109)
ARMS=("free_field","history_free","strict_free","magnitude")
TEST=("sim_validation","new_forcing")


def base_spatial(data):
    manifest=read_json(STATE/"data_receipt.json")
    fields={}
    for p,role in ROLES.items():
        local=STATE_CACHE/f"{role}.pt"
        assert sha_file(local)==manifest["roles"][role]["cache"]
        a=torch.load(local,map_location="cpu",weights_only=False)
        lookup={key(r):i for i,r in enumerate(a["rows"])}
        idx=[lookup[key(r)] for r in data[p]["rows"]]
        assert torch.equal(a["fields"]["x"][idx],data[p]["x"])
        fields[p]=a["fields"]["spatial_midpoint"][idx]
    q=read_json(TRANSFER/"issue.json")
    path=RAW_TRANSFER/q["issued_path"]
    assert sha_file(path)==q["issued_sha256"]
    a=torch.load(path,map_location="cpu",weights_only=False)
    lookup={key(r):i for i,r in enumerate(a["rows"])}
    idx=[lookup[key(r)] for r in data["new_forcing"]["rows"]]
    assert torch.equal(a["x"][idx],data["new_forcing"]["x"])
    fields["new_forcing"]=a["prediction"]["spatial_midpoint"][idx]
    return fields


def predict(m,data,table,arm,i,spatial):
    x,full,b,h,r,_=choose(data,table,"native_warp",i)
    center=h if arm=="strict_free" else full
    visible=h if arm in ("history_free","strict_free") else b
    d,raw=m(x,center,visible,h,r,"free_field")
    if arm=="magnitude":
        direction=full-spatial[i].cuda()
        d=anomaly(direction*raw.mean(1,keepdim=True).tanh())
    return center,d


def train(panel,table,order,arm,seed,path,spatial):
    path.mkdir(exist_ok=True,parents=True)
    stamp=path/"receipt.json"
    if stamp.exists():
        r=read_json(stamp)
        assert r["definition"]==sha_file(SPEC) and read_json(path/"order.json")==order
        assert all(sha_file(path/k)==v for k,v in r["products"].items())
        return 0
    torch.manual_seed(seed)
    m=Head().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.0008,weight_decay=.0001)
    log=[]
    for step,i in enumerate(order,1):
        base,d=predict(m,panel,table,arm,i,spatial)
        if step==1:
            assert not d.count_nonzero()
        e=((base+d-panel["y"][i].cuda())/SCALE).square()
        opt.zero_grad(set_to_none=True)
        e.mean().backward()
        grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        if step==2:
            assert m.issue.weight.grad.norm()>0
        opt.step()
        log.append([float(v) for v in (step,e.mean(),e[:,:,:1].mean(),e[:,:,:5].mean(),e[:,:,-5:].mean(),grad,d.square().mean())])
        if step in STEPS:
            torch.save(m.state_dict(),path/f"step{step}.pt")
    assert np.isfinite(log).all()
    pd.DataFrame(log,columns=["step","scaled_mse","first","early5","late5","gradient","increment_energy"]).to_csv(path/"train.csv",index=False)
    write(path/"order.json",order)
    write(stamp,dict(definition=sha_file(SPEC),updates=len(order),parameters=sum(t.numel() for t in m.parameters()),
                     products={a.name:sha_file(a) for a in path.iterdir() if a.name!="receipt.json"}))
    return len(order)


@torch.inference_mode()
def evaluate(path,arm,seed,step,roles,spatial):
    f=path/f"step{step}.pt"
    r=read_json(path/"receipt.json")
    assert r["products"][f.name]==sha_file(f)
    m=Head().cuda().eval().requires_grad_(False)
    m.load_state_dict(torch.load(f,map_location="cuda",weights_only=True))
    output=[]
    signed=[]
    for role in TEST:
        data=roles[role]
        table=pd.DataFrame(data["rows"])
        y=data["y"]
        out=[]
        energy=[]
        for k in range(0,len(table),8):
            ids=list(range(k,min(k+8,len(table))))
            base,d=predict(m,data,table,arm,ids,spatial[role])
            e=y[ids].cuda()-base
            out.append((base+d).cpu())
            energy.extend(torch.stack((e.square().mean((1,2,3,4)),2*(e*d).mean((1,2,3,4)),d.square().mean((1,2,3,4))),1).cpu().tolist())
        rows=[dict(r,actual_dt_s=r["dt"],source_equivalent_dt_s=r["dt"],case=str(r["group"])) for r in table.to_dict("records")]
        point=SimpleNamespace(rows=rows,target=y,mask=torch.ones_like(y[:,0],dtype=torch.bool))
        output.extend(dict(v,role=role) for v in records(point,torch.cat(out),"free_replication",arm,step,seed))
        signed.extend(dict(r,role=role,arm=arm,checkpoint=step,seed=seed,baseline=z[0],twice_dot=z[1],energy=z[2])
                      for r,z in zip(rows,energy))
    return output,signed


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    roles=calibrated_panels()
    spatial=base_spatial(roles)
    definition=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"FREE_REPLICATION.md"),
                    first_fit=sha_file(FIRST/"receipt.json"),calibrated=sha_file(ROOT/"calibrated_centers.json"),
                    spatial=sha_file(STATE/"data_receipt.json"),transfer=sha_file(TRANSFER/"issue.json"),arms=list(ARMS),seeds=list(SEEDS))
    if SPEC.exists():
        assert read_json(SPEC)==definition
    else:
        write(SPEC,definition)
    t=pd.DataFrame(roles["sim_fit"]["rows"])
    output=[]
    signed=[]
    updates=0
    fits={}
    for seed in SEEDS:
        order=schedule(t,seed)
        if seed==42:
            assert order==read_json(FIRST/"free_field/order.json")
        for arm in ARMS:
            if seed==42 and arm=="free_field":
                folder=FIRST/arm
                assert sha_file(folder/"receipt.json")==read_json(FIRST/"receipt.json")["fits"][arm]
            else:
                folder=OUT/str(seed)/arm
                updates+=train(roles["sim_fit"],t,order,arm,seed,folder,spatial["sim_fit"])
                fits[f"{seed}/{arm}"]=sha_file(folder/"receipt.json")
            for step in STEPS:
                a,b=evaluate(folder,arm,seed,step,roles,spatial)
                output.extend(a)
                signed.extend(b)
            print(seed,arm,"trained and scored",flush=True)
    z=pd.DataFrame(output)
    keys=["domain","role","file","origin","member","seed","rate","arm","checkpoint"]
    assert not z.duplicated([*keys,"lead"]).any() and z.groupby(keys).lead.nunique().eq(20).all()
    z=z.assign(first=z.mse.where(z.lead.eq(1)),early5=z.mse.where(z.lead.le(5)),late5=z.mse.where(z.lead.ge(16)))
    z.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(signed).to_csv(OUT/"utility.csv.gz",index=False,compression=GZIP)
    write(OUT/"receipt.json",dict(definition=sha_file(SPEC),fits=fits,updates=updates,expected_updates=len(fits)*STEPS[-1],
          first_seed_reused=True,new_native_denoises=0,products={p.name:sha_file(p) for p in OUT.glob("*.csv.gz")}))


if __name__=="__main__":
    main()
