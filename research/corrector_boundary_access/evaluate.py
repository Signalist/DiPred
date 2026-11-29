"""Release and score signed direct heads with matched historical references."""
from collections import defaultdict
from os import link
from types import SimpleNamespace

import torch

from research.corrector.run import sha
from research.corrector_anchored_history.references import materialize_norm
from research.corrector_anchored_history.stack import full_main
from research.corrector_cross_window_spacetime.interventions import donor_pairs
from research.corrector_cross_window_spacetime.scoring import Scorebook, paired
from research.corrector_incremental_structure.validation import reuse_period_cache
from research.corrector_residual_feedback.data import guard
from research.corrector_residual_feedback.run import references
from research.corrector_spacetime_validation.expansion import period_data
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_spacetime_validation.outer import subset
from research.corrector_transfer_diagnosis.candidates import baseline_outputs, candidate_output
from research.corrector_transfer_diagnosis.development import keyed_table
from research.corrector_transfer_diagnosis.evaluate import independent_score
from research.corrector_transfer_diagnosis.historical import pressure_views
from research.corrector_transfer_diagnosis.references import basis_from
from research.corrector_window_study.data import read_json

from .analysis import contrasts
from .data import assemble
from .experiment import load, row
from .loss import flow_offsets
from .model import design, features, historical_residual
from .protocol import ANCHORED, OUT, PRESSURE, PREVIOUS, ROOT, window_plan

BASELINES=("I0_MSE_500","IB_EN","ID_TM2","AE0_EN","AE1_EN")


class BoundaryScorebook(Scorebook):
    def __init__(self):
        super().__init__()
        self.coverage=[]

    def add_boundaries(self, info, groups, data, guess, target, history):
        super().add_boundaries(info,groups,data,guess,target,history)
        per_window=(2*guess*target-guess.square()).mean((1,2,3,4))
        per_track=torch.stack([per_window[ix].mean() for ix in groups.values()])
        self.coverage.append(dict(info,positive_windows=int((per_window>0).sum()),windows=len(per_window),
                                  positive_tracks=int((per_track>0).sum()),tracks=len(per_track)))
        offset1,offset2=flow_offsets(data.p.double(),data.x.double(),1.).unbind(2)
        pred1,pred2=guess[:,:,:2].unbind(2)
        truth1,truth2=target[:,:,:2].unbind(2)
        for label,a,b in (
            ("flow_boundary_second_1",pred1+offset1,truth1+offset1),
            ("flow_boundary_second_2",pred2-2*pred1+offset2,truth2-2*truth1+offset2),
        ):
            for channel,selection in (("all",slice(None)),("u",slice(0,1)),("v",slice(1,2))):
                p,y=a[:,selection],b[:,selection]
                data_rows=torch.stack([z.flatten(1).mean(1) for z in
                                       ((p-y).square(),p.square(),y.square(),p*y)],dim=1).cpu().numpy()
                means={key:data_rows[ix].mean(0) for key,ix in groups.items()}
                rows=[("trajectory",key,vector) for key,vector in means.items()]
                overall=sum(means.values())/len(means)
                for kind,key,vector in [("all","all",overall),*rows]:
                    error,energy,target_energy,dot=map(float,vector)
                    self.boundary.append(dict(info,structure=label,channel=channel,cohort=kind,identity=key,
                                              matching_mse=error,prediction_energy=energy,target_energy=target_energy,
                                              cosine=dot/max((energy*target_energy)**.5,1e-30)))

    def write(self):
        for name in ("scores","leads","trajectories","regimes","channels"):
            keyed_table(OUT/f"{name}.csv",getattr(self,name))
        keyed_table(OUT/"boundary_matching.csv",self.boundary)
        keyed_table(OUT/"positive_gain_coverage.csv",self.coverage)
        keyed_table(OUT/"holdout_results.csv",[r for r in self.scores if r["split"].startswith("holdout_")])


@torch.inference_mode()
def forecast(net,z,scale):
    return torch.cat([net(part)*scale for part in z.split(8)])


@torch.inference_mode()
def perturb(study,data,train,models,initial,scale,scope,selected):
    names=list(dict.fromkeys(("R-local_J4","R-endpoint_J4","R-endpoint_MSE",selected)))
    rows=[]
    prior=historical_residual(data.x,data.previous_p)
    donor_history=historical_residual(train.x,train.previous_p)
    match=list(donor_pairs(data.cases,train.cases))
    variants={"correct":prior,"reverse":prior.flip(2)}
    for n in (1,2):
        copy=prior.clone()
        copy[:,:,-n:]=0
        variants[f"mask_last{n}"]=copy
    all_idx=list(range(len(data.cases)))
    for name in names:
        rec=models[name]
        branch=rec["specification"]["branch"]
        if branch=="CR0":
            continue
        net=load(rec,6000,data.p.device,initial)
        def predict(ids,h):
            z=design(data.x[ids],data.p[ids],study.norm,scale,branch,h)
            y=forecast(net,z,scale).double()
            return (data.p[ids].double()+y-data.y[ids].double()).square().mean((1,3,4))
        correct=predict(all_idx,prior)
        def summary(label,ids,estimate):
            groups=defaultdict(list)
            for j,i in enumerate(ids):
                groups[data.cases[i]["file"]].append(j)
            pre=torch.stack([correct[ids][v].mean(0) for v in groups.values()]).cpu().numpy()
            post=torch.stack([estimate[v].mean(0) for v in groups.values()]).cpu().numpy()
            for i in range(20):
                rows.append(dict(split=scope,arm=name,intervention=label,lead=i+1,windows=len(ids),
                                 **paired(pre[:,i],post[:,i])))
        for key,current in variants.items():
            summary(key,all_idx,correct if key=="correct" else predict(all_idx,current))
        if match:
            ids, donors=map(list,zip(*match))
            assert all(data.cases[i]["re"]==train.cases[j]["re"] and data.cases[i]["file"]!=train.cases[j]["file"]
                       for i,j in match)
            summary("same-Re-other-track",ids,predict(ids,donor_history[donors]))
    keyed_table(OUT/f"history_interventions_{scope}.csv",rows)
    return dict(scope=scope,windows=len(all_idx),matched=len(match),pairs=[
        dict(target=data.cases[i]["file"],target_start=data.cases[i]["start"],
             donor=train.cases[j]["file"],donor_start=train.cases[j]["start"]) for i,j in match])


@torch.inference_mode()
def score(study,view,scope,models,refs,choices,book,proof,initial,basis,extra=None):
    data=view.data
    scale=view.scale
    h,designs=features(data,study,scale)
    base=baseline_outputs(view)
    outputs={"Native":base["Native"],"S3":base["S3"],"B_old":base["B"]}
    for name in BASELINES:
        if name in refs:
            outputs[name]=candidate_output(study,view,refs[name],refs[name]["fixed"],basis)
    if extra:
        from research.corrector_cross_window_spacetime.model import design as old_design
        for name, rec in extra.items():
            z=designs["CR0"] if name=="CR0_MSE" else old_design(data.x,data.p,study.norm,scale,"CR-RP",h,view.historical)
            outputs[name]=forecast(load(rec,6000,data.p.device,initial),z,scale)
    policies=("fixed",) if scope.startswith("holdout_") else ("fixed","selected")
    for policy in policies:
        for name,value in outputs.items():
            step=refs[name]["fixed"] if name in refs else (0 if name=="Native" else 6000)
            book.add(scope,policy,name,data,value,scale,step)
    for name,rec in models.items():
        branch=rec["specification"]["branch"]
        saved={}
        for policy in policies:
            step=6000 if policy=="fixed" else choices["model_checkpoint"][name]
            if step not in saved:
                net=load(rec,step,data.p.device,initial)
                output=forecast(net,designs[branch],scale)
                saved[step]=net,output
            net,output=saved[step]
            book.add(scope,policy,name,data,output,scale,step)
            choice=choices["extended" if policy=="fixed" else "early_checkpoint"]["arm"]
            pressure_chosen=scope.startswith("holdout_") and choices["pressure"]["arm"]==name
            if name==choice or pressure_chosen:
                altered=SimpleNamespace(**vars(data))
                altered.y=data.y.roll(1,0)+.03125
                replacement=design(altered.x,altered.p,study.norm,scale,branch,
                                   historical_residual(altered.x,altered.previous_p))
                assert torch.equal(replacement,designs[branch])
                assert torch.equal(forecast(net,replacement[:8],scale),output[:8])
                n=independent_score(data,output)
                assert abs(n-book.scores[-1]["mse"])<1e-15
                proof.append(dict(split=scope,policy=policy,arm=name,step=step,sha256=row(rec,step)["sha256"],
                                  numpy_mse=n,future_target_invariant=True))
    print("SCORED",scope,len(data.cases),len(models),flush=True)


@torch.inference_mode()
def evaluate(study,frozen):
    from .publication import benchmark, fields
    from .release import deliver

    assert guard(OUT)==frozen
    assert all(sha(ROOT/k)==v for key in ("source","checkpoints") for k,v in frozen[key].items())
    init=references()[2]
    anchor=read_json(ANCHORED/"FROZEN.json")
    basis=basis_from(anchor)
    reference=read_json(ANCHORED/"reference_plan.json")
    specs=window_plan()
    old=study.get("development")[0]
    norm=materialize_norm(anchor["normalization"],old.p)
    extended=assemble(study,specs["development_extended"],old,"development_extended")
    book=BoundaryScorebook()
    proof,identities,donors=[],{},[]
    choices=frozen["selections"]
    records=read_json(OUT/"fits_main.json")["models"]
    train=study.get("train")[0]
    donors.append(perturb(study,train,train,records,init,study.scale,"train",choices["extended"]["arm"]))
    def collect(scope,data):
        view=full_main(study,data,reference,basis,norm,study.scale,scope)
        identities[scope]=view.identity
        score(study,view,scope,records,frozen["references"],choices,book,proof,init,basis,frozen["direct_references"])
        return view
    dev=collect("development",old)
    runtime=benchmark(study,dev,records,choices,init)
    fields(study,dev,records,choices,init)
    collect("development_extended",extended)
    donors.append(perturb(study,extended,train,records,init,study.scale,"development_extended",choices["extended"]["arm"]))
    del extended,dev
    held=study.historical()
    reuse_period_cache(study)
    continuous,trace=period_data(study,held)
    old_cache=study.cache.parent/PREVIOUS.name/"native"
    for source in old_cache.iterdir() if old_cache.is_dir() else ():
        destination=study.cache/"native"/source.name
        if not destination.exists() and source.suffix in (".pt",".json"):
            link(source,destination)
    late=subset(continuous,[i for i,r in enumerate(continuous.cases) if r["beyond_prior_window"]])
    further=assemble(study,specs["period_extended"],continuous,"period_extended")
    unique=SimpleNamespace(cases=continuous.cases+further.cases,
                           **{key:torch.cat((getattr(continuous,key),getattr(further,key)))
                              for key in ("p","x","y","previous_x","previous_p")})
    assert len({(r["file"],r["start"]) for r in unique.cases})==len(unique.cases)==264
    for scope,data in (("historical_test",held),("period",continuous),("period_new",late),
                       ("period_extended",further),("historical_unique",unique)):
        collect(scope,data)
    donors.append(perturb(study,further,train,records,init,study.scale,"period_extended",choices["extended"]["arm"]))
    for scope,view,refs in pressure_views(study,anchor,basis):
        label=scope.rsplit("_",1)[-1]
        assert {c["re"] for c in view.data.cases}=={PRESSURE[label]}
        fits=read_json(OUT/f"fits_{label}.json")["models"]
        view.scale=fits["R-endpoint_MSE"]["config"]["scale"]
        identities[scope]=view.identity
        score(study,view,scope,fits,refs,choices,book,proof,init,basis)
    book.write()
    from .release import replay_scores
    replay=replay_scores(book.scores)
    contrasts(book,frozen)
    native,truth=old.p[:1].double(),old.y[:1].double()
    zero=torch.equal(native+torch.zeros_like(native),native)
    oracle=float((native+(truth-native)-truth).abs().max())
    assert zero and oracle<1e-15
    atomic_json(OUT/"verification.json",dict(freeze_sha256=sha(OUT/"FROZEN.json"),scores=len(book.scores),
                                            leads=len(book.leads),numpy=proof,cohorts=identities,period=trace,
                                            interventions=donors,runtime=runtime,previous_replay=replay,
                                            direct_recovery=dict(zero_is_native=True,oracle_error=oracle)))
    deliver(frozen)
