"""Fit matched hidden cross-lead heads using actual measured and simulated fields."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from audit_bands import pair_terms
from crosslead_hidden import ARMS, HiddenCrosslead, fields_for, indexed_fields, model_inputs, normalize
from data_band import MatchedWindows
from fit_band_state import STEPS, VALIDATION
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import ROOT as PREVIOUS, records
from hidden_cache import HiddenArchive, RECORD
from initial_inputs import KEYS
from local_context_operator import SCALE
from medium_matching import matched_ids, ordered_draws
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP

ROOT=Path(__file__).resolve().parent
LR=.00065
ROLES=("mixed","measured")


def derangement(rows, seed):
    """Keep every replacement in the same scope and cadence, across different originals."""
    rng=np.random.default_rng(seed)
    roster=rows.reset_index(drop=True)
    order=np.empty(len(roster),dtype=np.int64)
    names=roster.file.to_numpy()
    for _,subset in roster.groupby("rate"):
        groups=[g.index.to_numpy() for _,g in subset.groupby("file")]
        width=max(map(len,groups))
        assert width*2<=len(subset),subset
        packet=np.concatenate([groups[i] for i in rng.permutation(len(groups))])
        order[packet]=np.roll(packet,width)
    assert len(np.unique(order))==len(roster)
    assert (names!=names[order]).all()
    assert (roster.rate.to_numpy()==roster.rate.to_numpy()[order]).all()
    return order.tolist()


def read_fields(panel, archive, indices=None):
    if indices is None:
        indices=list(range(len(panel.data["rows"])))
    x=panel.data["x"][indices]
    packet=archive.lookup(x)
    if len(indices)==len(panel.data["rows"]) and indices==list(range(len(indices))):
        return fields_for(panel,packet)
    # The Native feature archive only holds previously registered matched windows.
    sliced=dict(panel.data)
    for k in ("x","c","y","motion"):
        sliced[k]=sliced[k][indices]
    sliced["rows"]=sliced["rows"].iloc[indices].reset_index(drop=True)
    sliced["refs"]={k:v[indices] for k,v in sliced["refs"].items()}
    sliced["features"]=tuple(v[indices] for v in sliced["features"])
    return fields_for(type(panel)(panel.scope,sliced,panel.direct[indices],panel.initial[indices]),packet)


def forward(net, inputs, arm, erase=False, stop=False):
    return net(*inputs,parallel=arm=="hidden_parallel",erase=erase,stop=stop)


@torch.inference_mode()
def prediction(net, field, arm, erase=False, stop=False):
    out=[forward(net,block,arm,erase=erase,stop=stop) for block in zip(*(q.split(8) for q in field))]
    return tuple(torch.cat(p).cpu() for p in zip(*out))


def load(path, step):
    note=read_json(path/"receipt.json")
    weight=path/f"step{step}.pt"
    assert sha_file(weight)==note["products"][weight.name]
    head=HiddenCrosslead().cuda().eval()
    head.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
    return head


def train(path, arm, features, fixed, y, indices, seed, identity, evaluations, smoke):
    if not smoke and (path/"receipt.json").exists():
        result=verify(path)
        assert result["definition"]==identity and read_json(path/"order.json")==indices
        return
    torch.manual_seed(seed)
    model=HiddenCrosslead().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.001)
    trace,valid=[],[]
    start=perf_counter()
    for step,idx in enumerate(indices,1):
        d,s,st=forward(model,tuple(x[idx] for x in features),arm)
        output=fixed[idx]+d
        risk=(output-y[idx]).square()
        optimizer.zero_grad(set_to_none=True)
        (risk.mean()/SCALE**2).backward()
        grad=nn.utils.clip_grad_norm_(model.parameters(),.8)
        enc=model.packet[0].weight.grad.norm()
        trans=model.transition.weight.grad.norm()
        key=model.lookup.weight.grad.norm()
        dec=model.decode[-1].weight.grad.norm()
        if step==1:
            assert torch.equal(output,fixed[idx]) and s.var()>0 and dec>0
        if step==2:
            assert enc>0 and trans>0 and key>0
        if step in (2,160,480,960):
            assert torch.equal(output[:,:,0],fixed[idx,:,0])
        optimizer.step()
        meters=(risk.mean(),risk[:,:,0].mean(),risk[:,:,:5].mean(),risk[:,:,-5:].mean(),
                d.square().mean(),st.square().mean(),s.var(),grad,enc,trans,key,dec)
        trace.append([step,*torch.stack(meters).detach().cpu().tolist()])
        if not smoke and step in STEPS:
            torch.save(model.state_dict(),path/f"step{step}.pt")
        if not smoke and step in VALIDATION:
            model.eval()
            for p,cues in evaluations:
                r=(p.base().cpu()+prediction(model,cues[arm],arm)[0]-p.data["y"].cpu()).square().mean((1,3,4))
                scene=pd.DataFrame(r.numpy()).groupby(p.data["rows"].file.to_numpy()).mean().mean()
                valid.append(dict(step=step,scope=p.scope,mse=scene.mean(),first=scene.iloc[0],
                                  early5=scene.iloc[:5].mean(),late5=scene.iloc[-5:].mean()))
            model.train()
    assert np.isfinite(trace).all()
    if not smoke:
        names=["step","mse","first","early5","late5","energy","state_energy","state_variance","gradient",
               "encoder_gradient","transition_gradient","attention_gradient","readout_gradient"]
        pd.DataFrame(trace,columns=names).to_csv(path/"train.csv",index=False)
        pd.DataFrame(valid).to_csv(path/"validation.csv",index=False)
        write(path/"order.json",indices)
        save_receipt(path,"receipt.json",definition=identity,arm=arm,updates=len(indices),batch_windows=len(indices[0]),
                     parameters=sum(v.numel() for v in model.parameters()),fit_and_validation_wall_s=perf_counter()-start)


def signed_rows(rows, panel, arm, variant, fold, seed, step, prediction_value, correction):
    truth=panel.data["y"].cpu()
    reference=truth-(prediction_value-correction)
    items=panel.data["rows"][KEYS].to_dict("records")
    windows={"whole":(reference,correction),"early5":(reference[:,:,:5],correction[:,:,:5]),
             "last5":(reference[:,:,-5:],correction[:,:,-5:]),
             "demeaned":(reference-reference.mean(2,keepdim=True),correction-correction.mean(2,keepdim=True))}
    for region,(r,d) in windows.items():
        score=pair_terms(r,d)
        rows.extend(dict(scope=panel.scope,arm=arm,variant=variant,region=region,fold=fold,seed=seed,
                         checkpoint=step,**row,reference_mse=r0,twice_alignment=a,energy=e,updated_mse=f)
                    for row,(r0,a,e,f) in zip(items,score.tolist()))


def run(seed, role, arms, smoke):
    torch.backends.cuda.matmul.allow_tf32=False
    data=MatchedWindows()
    archive=HiddenArchive()
    out=ROOT/f"fits/{role}_{seed}"
    identity=dict(code={n:sha_file(ROOT/n) for n in ("fit_hidden.py","crosslead_hidden.py","SCREEN_PROTOCOL.md")},
                  captured=sha_file(RECORD/"receipt.json"),source=data.provenance,role=role,seed=seed,
                  arms=list(arms),steps=list(STEPS),state_capacity="same in all five arms",
                  optimizer=dict(name="AdamW",lr=LR,weight_decay=.001,gradient_clip=.8))
    if not smoke:
        out.mkdir(exist_ok=True,parents=True)
        config=out/"definition.json"
        if not config.exists():
            write(config,identity)
        assert read_json(config)==identity
    raw,utility,masks,saturation,fits=[],[],[],[],{}
    for f,_ in enumerate(FOLDS):
        a,b,panels,pairs,roster,*_=data.fold(f)
        m=len(a.data["rows"])
        members=matched_ids(pairs,m)
        m_train=members["measured"]
        n_train=[i-m for i in members["numerical"]]
        order=ordered_draws(pairs,m,STEPS[-1],seed+f)[role]
        if seed==42:
            assert order==read_json(PREVIOUS/f"fits/42/{role}/{f}/recurrent_seed/order.json")
        concise={i:j for j,i in enumerate(members["mixed"])}
        idx=[[concise[i] for i in row] for row in order]
        raw_source=[read_fields(p,archive,i) for p,i in ((a,m_train),(b,n_train))]
        n_measured=len(m_train)
        filtered_source=tuple(torch.cat(t) for t in zip(*raw_source))
        statistics=indexed_fields(filtered_source)
        scales=normalize(statistics if role=="mixed" else tuple(t[:n_measured] for t in statistics))
        source=[]
        evaluate=[]
        for j,(p,indices) in enumerate(((a,m_train),(b,n_train),*((p,None) for p in panels))):
            roster=p.data["rows"] if indices is None else p.data["rows"].iloc[indices]
            replacement=derangement(roster,seed+f*27+j)
            fields=raw_source[j] if j<2 else read_fields(p,archive,indices)
            payload=model_inputs(fields,scales,replacement)
            c=payload["hidden_aligned"][1]
            d=payload["hidden_mismatch"][1]
            torch.testing.assert_close(c.norm(dim=1),d.norm(dim=1),rtol=2e-6,atol=1e-7)
            saturation.append(dict(fold=f,scope=p.scope,cases=len(c),
                                   changed_direction_rms=float((c-d).square().mean().sqrt()),
                                   largest_norm_delta=float((c.norm(dim=1)-d.norm(dim=1)).abs().max())))
            known=roster[KEYS].to_dict("records")
            masks.extend(dict(fold=f,scope=p.scope,**a0,
                              replacement_file=known[i]["file"],replacement_boundary=known[i]["boundary"])
                         for a0,i in zip(known,replacement))
            if j<2:
                source.append(payload)
            else:
                evaluate.append((p,payload))
        values={k:tuple(torch.cat((u,v)) for u,v in zip(source[0][k],source[1][k])) for k in arms}
        fixed=torch.cat((a.base()[m_train],b.base()[n_train]))
        truth=torch.cat((a.data["y"][m_train],b.data["y"][n_train]))
        if smoke:
            for arm in arms:
                train(out,arm,values[arm],fixed,truth,idx[:5],seed,None,evaluate,True)
                print("verified real flow initialization, state gradient and signed output",f,arm,flush=True)
            return
        folder=out/str(f)
        folder.mkdir(exist_ok=True,parents=True)
        torch.save(tuple(tuple(x.cpu() for x in moment) for moment in scales),folder/"scales.pt")
        for arm in arms:
            key=f"{f}/{arm}"
            path=out/key
            path.mkdir(exist_ok=True,parents=True)
            train(path,arm,values[arm],fixed,truth,idx,seed,sha_file(config),evaluate,False)
            fits[key]=sha_file(path/"receipt.json")
            for step in STEPS:
                net=load(path,step)
                for panel,cues in evaluate:
                    point=panel.base().cpu()
                    d,_,st=prediction(net,cues[arm],arm)
                    assert not d[:,:,0].any()
                    records(raw,panel,f,arm,step,seed,point+d)
                    signed_rows(utility,panel,arm,"full_delta",f,seed,step,point+d,d)
                    if arm=="hidden_aligned":
                        erased,_,_=prediction(net,cues[arm],arm,erase=True)
                        torch.testing.assert_close(st,d-erased,rtol=1e-4,atol=3e-8)
                        records(raw,panel,f,"hidden_erased",step,seed,point+erased)
                        signed_rows(utility,panel,arm,"state_only",f,seed,step,point+d,d-erased)
            print("matched real hidden-field model",seed,role,f,arm,flush=True)
    data=with_columns(pd.DataFrame(raw))
    keys=["scope","file","boundary","rate","arm","checkpoint","seed"]
    assert not data.duplicated(keys+["lead"]).any() and data.groupby(keys).lead.nunique().eq(20).all()
    data.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(masks).to_csv(out/"matched_hidden_packets.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(saturation).to_csv(out/"packet_controls.csv",index=False)
    save_receipt(out,"receipt.json",definition=sha_file(config),fits=fits,updates=len(fits)*STEPS[-1],
                 scales={str(f):sha_file(out/f"{f}/scales.pt") for f in range(len(FOLDS))},
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    p.add_argument("--role",choices=ROLES,default="mixed")
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--smoke",action="store_true")
    opts=p.parse_args()
    run(opts.seed,opts.role,opts.arms,opts.smoke)
