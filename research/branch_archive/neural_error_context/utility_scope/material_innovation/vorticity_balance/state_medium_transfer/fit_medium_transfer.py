"""Train matched private-state wet/numerical cylinder models on fixed cross-fit anchors."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file,write
from fit_horizon_state import add_rows,fixed_forecast,open_cache,save_receipt
from fit_joint_modalities import numeric
from fit_measured_scope import with_columns
import fit_private as private
from fit_signed_state import inputs
import frame_reference
from initial_inputs import KEYS,fields,fold,observed,sources
from issue_numeric_seed import ROOT, OUT as NUMERIC,bind,source_view
from matched_reference import fixed_pairs
from medium_matching import matched_ids,ordered_draws,pair_windows,summarize
from private_state import features
from probe_repeatability import PANEL_NAMES
from regime_data import HISTORY
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_external import GZIP

OUT=ROOT/"fits"
ROLES=("measured","numerical","mixed")
MODES=("recurrent_seed","parallel_seed")
STEPS=(480,960)


@dataclass
class Panel:
    scope: str
    data: dict
    direct: torch.Tensor
    initial: torch.Tensor
    score: object = None
    references: dict = None

    def features(self):
        p=self.data
        return features(p,p["x"],self.initial,self.direct,frame_reference.rate_id(p,self.direct))

    def base(self):
        return fixed_forecast(self.direct,self.initial)


def numerically_issued():
    note=read_json(NUMERIC/"receipt.json")
    p=CACHE/note["cache"]
    assert note["cache_sha256"]==sha_file(p) and not note["future_targets_in_cache"]
    return torch.load(p,map_location="cpu",weights_only=False)["folds"]


def measured_panel(raw,bank,d,z,cached,score=None,scope="measured"):
    p=bind(observed(raw,bank),raw["refs"][HISTORY],raw["refs"]["native"],d,raw["y"],
           raw["rows"],raw["features"][:2])
    assert p["rows"][KEYS].to_dict("records")==cached
    return Panel(scope,p,d,z,score,raw["refs"])


def load_fold(f,held,measured,numerical):
    m,groups,middle,bank,issued=measured
    panels,encoded,source,experts,num_seed=numerical
    assert tuple(groups[f])==tuple(held)
    _,_,fit,p,legal,ids,scope=fold(m,held,middle,f)
    t=issued["folds"][f]
    d,w,z,u=(t[key].cuda() for key in ("primary_train","primary_outer","seed_train","seed_outer"))
    train_m=measured_panel(fit,bank,d,z,t["train_rows"])
    held_m=measured_panel(legal,bank,w,u,t["outer_rows"],inputs(p,ids),scope)
    print(f,"measured input and nested seed checked",flush=True)
    n_seed=num_seed[f]
    returned,(x,h,b),roster=source_view(source,experts[f])
    assert roster[KEYS].to_dict("records")==n_seed["train_rows"]
    d,z=(n_seed[key].cuda() for key in ("primary_train","seed_train"))
    train_n=Panel("numerical",bind(x,h,b,d,returned["y"],roster,returned["features"][:2]),d,z)
    for p in (train_m,train_n):
        assert set(p.data["rows"].group).isdisjoint(held)
    targets=[held_m]
    for scope,raw,prepared in zip(PANEL_NAMES,panels,encoded):
        _,indices=fold_arrays(raw["rows"].to_dict("records"),held)
        registered=raw["rows"].iloc[indices].reset_index(drop=True)
        original=n_seed["outer"][scope]
        assert registered[KEYS].to_dict("records")==original["outer_rows"]
        d,z=(original[key].cuda() for key in ("direct","initial"))
        current=bind(raw["x"][indices],raw["h"][indices],raw["b"][indices],d,raw["y"][indices],registered,
                     tuple(t[indices] for t in prepared["features"][:2]))
        refs={k:v[indices].cuda() for k,v in raw["refs"].items()}
        targets.append(Panel(scope,current,d,z,inputs(raw,indices),refs))
    print(f,"legal numerical and measured cases assembled",flush=True)
    return train_m,train_n,targets


def records(rows,target,f,arm,step,seed,point):
    tag="measured" if target.scope.startswith("measured") else "numerical"
    add_rows(rows,target.score,[(arm,step,point)],target.scope,seed,f)


def reference_rows(rows,f,seed,source,target,indices):
    basis=source[0]
    for held,cues in target:
        for arm,point in (("strong_fixed",held.direct),("seed_only",held.base()),("native",held.references["native"])):
            records(rows,held,f,arm,0,seed,point)
        if "simple_refit" in held.references:
            records(rows,held,f,"simple_refit",0,seed,held.references["simple_refit"])
    for role,items in indices.items():
        w=frame_reference.fit(basis[items],source[-1][items],source[-2][items])
        for held,cues in target:
            tx=held.direct+frame_reference.predict(cues[0],w,cues[-1])
            point=torch.cat((held.base()[:,:,:1],tx[:,:,1:]),dim=2)
            records(rows,held,f,"joint_ref_"+role,0,seed,point)


def run(seed,roles,modes):
    p,groups,middle,proof=sources()
    bank=fields((*p.values(),middle))
    panels,encoded,source,experts,data=numeric()
    num_seed=numerically_issued()
    out=OUT/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    config=out/"definition.json"
    identity=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"TRANSFER_PROTOCOL.md"),
                  matching=sha_file(ROOT/"medium_matching.py"),model=sha_file(Path(private.__file__).with_name("private_state.py")),
                  measured=proof,numerical=data,numeric_seed=sha_file(NUMERIC/"receipt.json"),
                  arms=list(modes),roles=list(roles),seed=seed,checkpoints=list(STEPS))
    if not config.exists():
        write(config,identity)
    assert read_json(config)==identity
    private.STEPS=STEPS
    rows,registry,fits=[],[],{}
    for f,held in enumerate(FOLDS):
        a,b,targets=load_fold(f,held,(p,groups,middle,bank,open_cache()),
                             (panels,encoded,source,experts,num_seed))
        matches,table=pair_windows(summarize(a.data),summarize(b.data),f)
        registry.append(table)
        number=len(a.data["rows"])
        paired=ordered_draws(matches,number,STEPS[-1],seed+f)
        selected=matched_ids(matches,number)
        assert all(len({(i<number) for i in r})==2 and sum(i<number for i in r)==4 for r in paired["mixed"])
        train=tuple(torch.cat((x,y)) for x,y in zip(a.features(),b.features()))
        target=torch.cat((a.data["y"],b.data["y"]))
        direct=torch.cat((a.direct,b.direct))
        base=torch.cat((a.base(),b.base()))
        cases=[(held,held.features()) for held in targets]
        reference_rows(rows,f,seed,(*train,target-direct),cases,selected)
        for role in roles:
            for arm in modes:
                name=f"{role}/{f}/{arm}"
                path=out/name
                path.mkdir(parents=True,exist_ok=True)
                private.train(path,train,base,target,paired[role],arm,seed,sha_file(config))
                fits[name]=sha_file(path/"receipt.json")
                for step in STEPS:
                    model=private.load(path,step)
                    for target_view,inp in cases:
                        delta,_=private.predict(model,inp,arm)
                        baseline=target_view.base().cpu()
                        forecast=baseline+delta
                        assert torch.equal(forecast[:,:,0],baseline[:,:,0])
                        records(rows,target_view,f,role+"_"+arm,step,seed,forecast)
                print(seed,f,role,arm,"matched medium panel scored",flush=True)
    raw=with_columns(pd.DataFrame(rows))
    key=["scope","file","rate","boundary","arm","checkpoint"]
    assert not raw.duplicated(key+["lead"]).any() and raw.groupby(key).lead.nunique().eq(20).all()
    raw.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(registry,ignore_index=True).to_csv(out/"source_matches.csv",index=False)
    save_receipt(out,"receipt.json",definition=sha_file(config),fits=fits,updates=len(fits)*STEPS[-1],
                 matched_originals=True,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    parser.add_argument("--roles",nargs="+",choices=ROLES,default=ROLES)
    parser.add_argument("--modes",nargs="+",choices=MODES,default=MODES)
    a=parser.parse_args()
    run(a.seed,a.roles,a.modes)
