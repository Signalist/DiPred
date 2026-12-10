"""Reconstruct frozen state predictors from existing observation-only issue archives."""
import inspect
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from acquire import fingerprint,save
from acquire_poitiers import CACHE,sha_file,write
from cylinder_data import BASE,HISTORY
from fit_anchor_factor import design
from fit_confidence import clock_apply
from fit_cylinder_state import features,predict
from history_basis import native_defaults
from issue_centres import CHOICES,OUTPUT,load_centres,observed
from motion_query import CANDIDATES,legal_bank
from motion_controls import transformed
from projected_phase import short_issues
from revision_data import REFS
from run_transfer import CALIBRATED,FrozenPanels,CALIBRATION
from run_innovations import read_json
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
RECEIPT=ROOT/"issue.json"
RAW="motion_support"


def path(domain):
    stamp=sha_file(ROOT/"PROTOCOL.md")[:12]
    return CACHE/f"cross-cadence-state-{domain}-{stamp}.pt"


def read(domain):
    result=read_json(RECEIPT)
    f=path(domain)
    assert result["outputs"][domain]["cache"]==sha_file(f) and result["new_native_denoises"]==0
    return torch.load(f,map_location="cpu",weights_only=False)


@torch.no_grad()
def read_frozen(f,feed,selected,table):
    x=feed["x"][selected].cuda().contiguous()
    archived={k:feed["shared"][k][selected].cuda() for k in REFS}
    b=archived["native"]
    short=short_issues(x,f.helper)
    p=dict(archived,x=x,support=short)
    design_data=design(p)
    engine=f.mid.engine
    h=archived["strong_state_history"]+engine.h(*design_data["history_recurrent"],"history_recurrent")[0]
    n=archived["prior_final"]+engine.n(*design_data["native_recurrent"],"native_recurrent")[0]
    assert engine.steps==[]
    h_independent=f.history.engine.run(x)
    assert f.history.engine.steps==[]
    rms=(h_independent-h).square().mean().sqrt()
    assert rms<.001,rms.item()
    with torch.enable_grad():
        center=f.mid.predict(x,.5*(h+n),table,b).detach()
        hist=f.history.predict(x,h_independent,table).detach()
    bank=dict(x=x,native=b,history_endpoint=h,hindcast=short,**{BASE:center})
    pure=dict(x=x,history_endpoint=h_independent,hindcast=short,**{HISTORY:hist})
    parallel=transformed(bank,table,"motion_parallel",{})
    packs={mode:legal_bank(bank if mode!="motion_zero_native" else pure,table,mode) for mode in CANDIDATES}
    raw={}
    for seed,(state,clock,controls,mlp) in f.seed.items():
        forecast=predict(state,bank,table,RAW)
        calibrated=clock_apply(clock,table,center,forecast-center)[0]
        k={RAW:forecast,CALIBRATED:calibrated,"motion_parallel":predict(mlp,parallel,table,"parallel")}
        k.update({mode:predict(controls[mode],packs[mode],table,arm) for mode,arm in CANDIDATES.items()})
        raw[str(seed)]={u:w.cpu() for u,w in k.items()}
    minimal={k:w.cpu() for k,w in bank.items()}
    minimal[HISTORY]=hist.cpu()
    assert all(t.isfinite().all() for t in minimal.values())
    return minimal,raw,rms.item()


def concatenate(pieces):
    return {k:torch.cat([a[k] for a in pieces]) for k in pieces[0]}


def install():
    configure()
    torch.set_num_threads(4)
    native_defaults()
    f=FrozenPanels()
    outputs={}
    latency=[]
    for domain in CHOICES:
        feed,source=observed(domain)
        meta=pd.DataFrame(feed["rows"]).assign(dx=f.mid.dx,dy=f.mid.dy)
        assert len(meta)==64 and meta.file.nunique()==16
        stamp=load_centres(domain)
        assert stamp["rows"]==feed["rows"] and stamp["observations"]==[fingerprint(p) for p in feed["x"]]
        parts=[]
        methods=[]
        for _,rows in meta.groupby("file",sort=False):
            idx=rows.index.to_list()
            started=perf_counter()
            bank,fields,rms=read_frozen(f,feed,idx,rows)
            torch.cuda.synchronize()
            latency.append(dict(domain=domain,file=rows.file.iloc[0],windows=len(rows),
                           ms=(perf_counter()-started)*1000,independent_history_rms=rms,new_native_denoises=0))
            parts.append(bank)
            methods.append(fields)
        values={seed:concatenate([m[seed] for m in methods]) for seed in methods[0]}
        bank=concatenate(parts)
        assert torch.equal(bank["x"],feed["x"]) and torch.equal(bank["native"],feed["shared"]["native"])
        if domain=="measured":
            parity={seed:{arm:float((values[seed][arm]-known[old]).square().mean().sqrt())
                          for arm,old in ((RAW,"rec_aligned"),("motion_parallel","par_aligned"))}
                    for seed,known in feed["pred"].items()}
            assert max(x for a in parity.values() for x in a.values())<1e-4,parity
        else:
            parity={}
        save(dict(bank=bank,forecasts=values,rows=meta.to_dict("records"),
                  observations=stamp["observations"]),path(domain))
        outputs[domain]=dict(cache=sha_file(path(domain)),observation_issue=sha_file(source),windows=len(meta),
                             original_files=meta.file.nunique(),known_measured_rms=parity)
        print(domain, len(meta),parity,flush=True)
    table=ROOT/"timing.csv"
    pd.DataFrame(latency).to_csv(table,index=False)
    write(RECEIPT,dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PROTOCOL.md"),center_archive=sha_file(OUTPUT),
          frozen_definition=sha_file(CALIBRATION),weights=f.weights,features=sha_file(inspect.getfile(features)),
          readout=sha_file(inspect.getfile(predict)),target_reads=0,new_native_denoises=0,outputs=outputs,
          table=sha_file(table)))


if __name__=="__main__":
    install()
