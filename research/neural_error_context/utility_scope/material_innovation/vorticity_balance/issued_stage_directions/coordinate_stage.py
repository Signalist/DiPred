"""Change the predictive coordinate chart without changing the issued stage span."""
import argparse
from dataclasses import replace

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from data_band import MatchedWindows
from fit_episode import FITS,strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_stage import ROOT,STEPS,fit,predict,restore,split_utility
from hidden_cache import HiddenArchive,RECORD,tensor_keys
from medium_matching import matched_ids
from probe_directions import pack
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from stage_geometry import DIM,stitch
from train_prefix import configure

MODES=("coordinate_history","coordinate_displaced","coordinate_terminal")


def rotate(base,reference,valid):
    x=base.double()
    cos=(x.mT@reference.double())/DIM
    u,s,v=torch.linalg.svd(cos,full_matrices=False)
    y=x@(u@v)
    if valid.any():
        torch.testing.assert_close((y@y.mT)[valid],(x@x.mT)[valid],atol=1e-8,rtol=1e-6)
    return y.to(base),s


def reindex(case):
    base=case.banks["stage_updates"]
    own=case.banks["history_modes"]
    options={"coordinate_history":own,"coordinate_displaced":own.roll(3,dims=3),
             "coordinate_terminal":case.banks["terminal_modes"]}
    geometry={a:rotate(base,p,case.mask) for a,p in options.items()}
    return replace(case,banks={k:v[0] for k,v in geometry.items()}),{k:v[1] for k,v in geometry.items()}


def run(role,smoke):
    torch.backends.cuda.matmul.allow_tf32=False
    bank,archive=MatchedWindows(),HiddenArchive()
    previous=FITS/f"{role}_prefix_42_480"
    out=ROOT/"coordinate"/f"{role}_42"
    proof=out/"definition.json"
    identity=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"COORDINATES.md"),
                  frozen=sha_file(previous/"receipt.json"),architecture=sha_file(ROOT/"stage_direction_head.py"),
                  data=bank.provenance,native=sha_file(RECORD/"receipt.json"),role=role,arms=list(MODES))
    if not smoke:
        out.mkdir(exist_ok=True,parents=True)
        if not proof.exists():
            write(proof,identity)
        assert read_json(proof)==identity
    predictions,utility,components,stats,fits=[],[],[],[],{}
    for fold,_ in enumerate(FOLDS):
        a,b,panels,matches,_,cutoff,*_=bank.fold(fold)
        n=len(a.data["rows"])
        ix=matched_ids(matches,n)
        spec=[(a,ix["measured"]),(b,[j-n for j in ix["numerical"]])]
        spec=spec if role=="mixed" else spec[:1]
        anchor,proxy=strategy(role,fold,42,cutoff)
        cases=[reindex(pack(p,ids,archive,anchor,proxy))[0] for p,ids in spec]
        u=stitch(*cases) if role=="mixed" else cases[0]
        y=torch.cat([p.data["y"][ids] for p,ids in spec])
        order=read_json(previous/str(fold)/"direct_moment"/"order.json")
        if smoke:
            for arm in MODES:
                fit(out,u,y,order[:4],[],arm,42,None,True)
            print("per-block physical projector unchanged, rank matched, both gradients",flush=True)
            return
        seen={x for p,ids in spec for x in tensor_keys(p.data["x"][ids])}
        held=[]
        for p in panels:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            z,sim=reindex(pack(p,slice(None),archive,anchor,proxy))
            held.append((p,z))
            records(predictions,p,fold,"coordinate_anchor",0,42,z.anchor.cpu())
            for name,cs in sim.items():
                average=cs.mean((1,2,3)).cpu().tolist()
                for row,value in zip(p.data["rows"][["file","group","boundary","rate"]].to_dict("records"),average):
                    stats.append(dict(**row,scope=p.scope,fold=fold,arm=name,first=value[0],middle=value[1],last=value[2]))
        for arm in MODES:
            where=out/str(fold)/arm
            where.mkdir(exist_ok=True,parents=True)
            fit(where,u,y,order,held,arm,42,sha_file(proof))
            fits[f"{fold}/{arm}"]=sha_file(where/"receipt.json")
            for step in STEPS:
                model=restore(where,step)
                for p,z in held:
                    d,action,free,_=predict(model,z,arm)
                    point=z.anchor.cpu()+d
                    records(predictions,p,fold,arm,step,42,point)
                    signed_rows(utility,p,arm,role,fold,42,step,point,d)
                    if step==480:
                        components.extend(split_utility(p,z,action,free,arm,fold,step,42))
            print("same stage subspace with a different coordinate chart",role,fold,arm,flush=True)
    table=with_columns(pd.DataFrame(predictions))
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not table.duplicated(key+["lead"]).any() and table.groupby(key).lead.nunique().eq(20).all()
    table.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(components).to_csv(out/"component_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(stats).to_csv(out/"coordinate_affinity.csv",index=False)
    save_receipt(out,"receipt.json",definition=sha_file(proof),fits=fits,updates=len(fits)*STEPS[-1],
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role",choices=("mixed","measured"),default="mixed")
    p.add_argument("--smoke",action="store_true")
    v=p.parse_args()
    configure()
    run(v.role,v.smoke)
