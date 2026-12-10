"""Cross-fit persistent phase readers, issue locked arrays, and score old masked cases."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from calibration_data import held_archive, held_fold, source
from differential_data import Support
from fit_dynamic import setup
from fit_mixed_piv import base_meta
from fit_phase import GZIP, output_rows, save, trusted
from phase_basis import fit as ridge_fit, infer, limit, reconstruct, rms, weights
from phase_state import STEPS
from piv_bridge import SPLITS, common, loaded_bridge
from refinement_net import build
from ridge_field_refinement import forecast
from run_phase import OUT as PRIOR_PHASE, SEEDS, locked
from stage_refinement_fields import filestamp, trusted_bank
from train_phase_state import draws, nnorm, packet, risk, source_data

from persistent_model import ARMS, LINEAR, PersistentPhaseState, basis_features, feed

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
PRIMARY = 180
CORRECTION_LABELS = ("signed_persistent","signed_initial")


def train_neural(arm,p,rows,y,seed,root):
    torch.manual_seed(seed)
    m = PersistentPhaseState(p["instant"].shape[-1]).cuda()
    device = p["instant"].device
    strength = p["mse0"].mean().clamp_min(1e-12).item()
    ids = torch.arange(len(rows),device=device)
    opt = torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.003)
    with torch.no_grad():
        a,_ = m(*feed(p,arm,ids))
        assert torch.count_nonzero(a)==0
        torch.testing.assert_close(risk(a,p,ids),p["mse0"])
    models,log = {},[]
    for step,inds in enumerate(draws(rows,seed),start=1):
        i = torch.as_tensor(inds,device=device)
        opt.zero_grad(set_to_none=True)
        a,state = m(*feed(p,arm,i))
        y_lead = risk(a,p,i)
        (y_lead.mean()/strength).backward()
        grad = nnorm(m)
        sgrad = nnorm(m.support)
        cgrad = float(m.output.weight.grad[:,40:].norm())
        if step==2:
            assert grad>0 and sgrad>0 and cgrad>0
        if step in (2,PRIMARY):
            with torch.no_grad():
                d = reconstruct(p["q"][i],a*p["scale"][i],p["base"][i])
                actual = rms(p["base"][i]+d-y[i]).square()
                torch.testing.assert_close(y_lead,actual,rtol=2e-4,atol=5e-9)
        energy = (a*p["scale"][i]).square().sum(-1)
        log.append(dict(update=step,mse=y_lead.mean().item(),first=y_lead[:,0].mean().item(),
                        early=y_lead[:,:5].mean().item(),late=y_lead[:,-5:].mean().item(),
                        correction_energy=energy.mean().item(),state_variance=state.item(),
                        gradient_norm=grad,support_gradient_norm=sgrad,context_gradient_norm=cgrad))
        opt.step()
        if step in STEPS:
            models[step] = {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
    loc=root/arm
    loc.mkdir(exist_ok=True)
    for step,m_ in models.items():
        torch.save(m_,loc/f"step{step}.pt")
    pd.DataFrame(log).to_csv(loc/"train.csv",index=False)
    save(loc,parameters=sum(p_.numel() for p_ in m.parameters()),draw_seed=seed,updates=STEPS[-1],
         context_gate=ARMS[arm][1],windows=len(rows),new_native_denoises=0,new_confirmation_opened=0)
    return models


@torch.no_grad()
def linear_heads(learn, p, root):
    w=weights(learn,p["instant"].device)*p["scale"].flatten().square()
    w=w/w.mean()
    out={}
    for arm,variant in LINEAR.items():
        model=ridge_fit(basis_features(p,variant),p["response"],w,penalty=.3)
        out[arm]={k:v.cpu() for k,v in model.items()}
    torch.save(out,root/"linear_fit.pt")
    return out


@torch.inference_mode()
def predictions(p, models, linear):
    model=PersistentPhaseState(p["instant"].shape[-1]).cuda()
    ids=torch.arange(len(p["instant"]),device=p["instant"].device)
    def field(a):
        return (p["base"]+reconstruct(p["q"],a*p["scale"],p["base"])).cpu()
    values,diag={},{}
    for arm, versions in models.items():
        for step,par in versions.items():
            model.load_state_dict(par)
            a,_=model(*feed(p,arm,ids))
            val=field(a)
            values[f"{arm}/{step}"]=val
            if step==PRIMARY and arm in CORRECTION_LABELS:
                z,_=model(*feed(p,arm,ids,evidence="empty_state"))
                s,_=model(*feed(p,arm,ids,evidence="shifted_state"))
                diag[arm]=(val,field(z),field(s))
    for arm,variant in LINEAR.items():
        model_={k:v.cuda() for k,v in linear[arm].items()}
        z=infer(basis_features(p,variant),model_)
        values[f"{arm}/{PRIMARY}"]=field(limit(z,p["cap"]))
    values[f"two_band_scale/{PRIMARY}"]=p["base"].cpu()
    return values,diag


def sensitivity(rows, seed, diagnostics, base):
    parts=[]
    for arm,(v,z,s) in diagnostics.items():
        m=rows.loc[rows.index.repeat(20)].reset_index(drop=True)
        parts.append(m.assign(arm=arm,seed=seed,lead=np.tile(np.arange(1,21),len(rows)),
                              correction_rms=rms(v-base).flatten().numpy(),
                              empty_rms=rms(v-z).flatten().numpy(),
                              shifted_rms=rms(v-s).flatten().numpy()))
    return pd.concat(parts,ignore_index=True)


def assert_base_parity(table, original):
    q=pd.read_csv(original)
    q=q[q.arm.eq("two_band_scale")]
    x=table[table.arm.eq("two_band_scale")]
    same=x.merge(q,on=["file","input_sha256","lead"],validate="one_to_one")
    assert len(same)==len(x)==len(q)
    np.testing.assert_allclose(same.mse_x,same.mse_y,rtol=4e-6,atol=3e-9)


def issue():
    from dataset_v5 import LOCAL

    setup()
    torch.set_num_threads(4)
    helper=Support()
    bank,_,_=source()
    archive=held_archive()
    old,note=trusted_bank("poitiers_inputs")
    frozen,memo=trusted_bank("poitiers_predictions")
    rate=np.full(len(old["rows"]),2)
    raw=common(pd.DataFrame(dict(rate=rate)),old["raw"])
    assert old["rows"]==frozen["rows"] and not memo["read_future"]
    f=note["scale"]
    prediction,old_effect={},[]
    for seed in SEEDS:
        for j in range(4):
            path=OUT/str(seed)/str(j)
            path.mkdir(exist_ok=True,parents=True)
            w,fac,scalar,ids=locked(seed,j)
            train,y,p=source_data(seed,j,bank,fac,scalar,helper)
            models={arm:train_neural(arm,p,train,y,seed,path) for arm in ARMS}
            simple=linear_heads(train,p,path)
            scope,rows,p0,truth,refs=held_fold(j,seed,archive)
            meta,*_=loaded_bridge(j)
            i=np.flatnonzero(meta.panel.eq(scope)&meta.group.isin(SPLITS[j]))
            assert base_meta(meta.iloc[i]).input_sha256.tolist()==rows.input_sha256.tolist()
            held=packet(p0,archive[2]["x"][i].cuda(),refs["native"].cuda(),forecast(p0,w)-p0.mean,fac,scalar,helper)
            points, interventions=predictions(held,models,simple)
            base=held["base"].cpu()
            result=[]
            for name,v in points.items():
                arm,step=name.split("/")
                output_rows(result,rows,arm,int(step),seed,v,truth.cpu(),base)
            frame=pd.DataFrame(result)
            original=PRIOR_PHASE/str(seed)/str(j)
            trusted(original,"held_leads.csv.gz")
            assert_base_parity(frame,original/"held_leads.csv.gz")
            frame.to_csv(path/"held_leads.csv.gz",index=False,compression=GZIP)
            e=sensitivity(rows[["file","group","rate","origin","input_sha256"]],seed,interventions,base)
            e.to_csv(path/"support_effect.csv.gz",index=False,compression=GZIP)
            save(path,scope=scope,seed=seed,fold=j,source_groups=sorted(train.group.unique().astype(int).tolist()),
                 held_groups=sorted(map(int,SPLITS[j])),source_files=sorted(train.file.unique()),anchor=ids,
                 children={arm:filestamp(path/arm/"receipt.json") for arm in ARMS},
                 source_code=filestamp(__file__),model_code=filestamp(HERE/"persistent_model.py"),
                 new_native_denoises=0,new_confirmation_opened=0)
            if j==3:
                key=str(seed)
                p1=build(raw["x"],raw["signed"],rate,raw["native"],old["specialist"][key]*f,old["additive"][key]*f)
                prior=(frozen["fields"][f"{seed}/matched_ridge"].cuda()*f-p1.mean)
                o=packet(p1,raw["x"].cuda(),raw["native"].cuda(),prior,fac,scalar,helper,units=f)
                torch.testing.assert_close(o["base"].cpu(),frozen["fields"][f"{seed}/two_band_scale"],rtol=6e-6,atol=2e-7)
                prediction[key],interventions=predictions(o,models,simple)
                m=pd.DataFrame(old["rows"])[["file","group","origin"]].assign(rate=2)
                old_effect.append(sensitivity(m,seed,interventions,o["base"].cpu()))
            print(seed,j,scope,"persistent heads and interventions frozen",flush=True)
    loc=OUT/"poitiers"
    loc.mkdir(exist_ok=True,parents=True)
    dest=LOCAL/"fixed_blend_residual"/"fixed_persistent_phase_poitiers.pt"
    tmp=dest.with_suffix(".part")
    torch.save(prediction,tmp)
    tmp.replace(dest)
    pd.concat(old_effect,ignore_index=True).to_csv(loc/"support_effect.csv.gz",index=False,compression=GZIP)
    save(loc,bank=dest.name,bank_sha=filestamp(dest),labels_read=False,
         source_models={str(s):filestamp(OUT/str(s)/"3"/"receipt.json") for s in SEEDS},
         new_native_denoises=0,new_confirmation_opened=0)


def score_old():
    from dataset_v5 import LOCAL
    from poitiers_refinement import old_data
    from score_external import measurements

    torch.set_num_threads(4)
    loc=OUT/"poitiers"
    issue_note=trusted(loc,"support_effect.csv.gz")
    path=LOCAL/"fixed_blend_residual"/issue_note["bank"]
    assert not issue_note["labels_read"] and filestamp(path)==issue_note["bank_sha"]
    p=torch.load(path,map_location="cpu",weights_only=True)
    old,truth_hash,future=old_data(True)
    records=[]
    for seed,values in p.items():
        for k,v in values.items():
            arm,step=k.split("/")
            rows=measurements(old["rows"],arm,int(seed),v,future["y"],future["mask"])
            records.extend(dict(x,checkpoint=int(step)) for x in rows)
    target=loc/"held_leads.csv.gz"
    pd.DataFrame(records).to_csv(target,index=False,compression=GZIP)
    out=loc/"score"
    out.mkdir(exist_ok=True)
    save(out,issue=filestamp(loc/"receipt.json"),point_table=filestamp(target),truth=truth_hash,
         new_native_denoises=0,new_confirmation_opened=0)
    print("Masked old Poitiers points scored from the prior lock",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("issue","poitiers"))
    (issue if p.parse_args().mode=="issue" else score_old)()
