"""Register and run a single state-matched shuffled control when development supports it."""
import numpy as np
import torch

from research.corrector.run import sha
from research.corrector_conditional_history.donors import candidates
from research.corrector_incremental_structure.fit import Fits
from research.corrector_residual_feedback.data import write_tensor
from research.corrector_simple_baseline.fit import table
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_window_study.data import read_json, tensor_sha

from .experiment import fit_queue
from .stack import train_view


def register(out,main):
    """Use the already locked development outcomes and the same loss for each control."""
    models=main["models"]
    stage=main["selection"]["history"].split("_",1)[0]
    effects={}
    for loss in ("MSE","EN"):
        normal=models[f"{stage}_{loss}"]["final"]["dev_mse"]
        no_history=models[f"A0_{loss}"]["final"]["dev_mse"]
        shuffled=models[f"{stage}_shuffle_{loss}"]["final"]["dev_mse"]
        effects[loss]=dict(versus_A0=1-normal/no_history,versus_shuffled=1-normal/shuffled)
    applies=all(min(row.values())>=.01 for row in effects.values())
    decision=dict(arm=f"{stage}_shuffle_matched_MSE",do_fit=applies,development=effects,
        rule="Chosen history stage improves both same-loss A0 and ordinary shuffle by at least 1% in both loss controls",
        hypothesis="A closer observed state may explain some of the correct-pairing advantage",
        predictors=["observed field RMS","Native change from the last observed frame",
                    "S3 correction RMS","I0 correction RMS"],
        standardization="trajectory-equal training moments per feature",
        matching="Same reference fold, Re and near time as the original plan, then draw from candidates with weights proportional to exp(-squared standardized distance)",
        quality_gate="The matched assignments must reduce mean squared state distance versus the frozen ordinary shuffle",
        use="Exploratory comparison with correct and ordinary shuffled MSE on locked evaluation cohorts",
        scope="main",budget=1,seed=42,stop=6000,selectable=False,
        main_freeze_sha256=sha(out/"MAIN_FROZEN.json"))
    path=out/"exploration_decision.json"
    if path.exists():
        assert read_json(path)==decision
    else:
        atomic_json(path,decision)
    return decision


@torch.inference_mode()
def matched_donors(view,schedule,standard,plan):
    from research.corrector_residual_optimization.fit import track_weights

    x,p=view.data.x.double(),view.data.p.double()
    rms=lambda a:a.square().mean((1,2,3,4)).sqrt()
    current=torch.stack((rms(x),rms(p-x[:,:,-1:]),rms(view.s3),rms(view.current-view.s3)),1)
    w=track_weights(view.data)[:,None]
    center=(current*w).sum(0)
    scale=((current-center).square()*w).sum(0).sqrt()
    normalized=((current-center)/scale.clamp_min(1e-12)).cpu().numpy()

    cases=view.data.cases
    assignment=[dict(case,re=(case["re"],fold)) for case,fold in zip(cases,view.fold.tolist())]
    eligible=candidates(assignment,plan["donor_slack"])
    random=np.random.default_rng(42)
    flat=schedule.numpy().ravel()
    picked=np.empty(len(flat),dtype=np.int64)
    for i,pool in enumerate(eligible):
        occurrences=np.flatnonzero(flat==i)
        distance=np.square(normalized[pool]-normalized[i]).sum(1)
        weight=np.exp(-(distance-distance.min()))
        picked[occurrences]=random.choice(pool,len(occurrences),p=weight/weight.sum())
    original=standard.flatten().numpy()
    assert np.array_equal(picked==flat,original==flat)
    def mean_gap(ids):
        return float(np.square(normalized[ids]-normalized[flat]).sum(1).mean())
    observations=dict(center=center.tolist(),scale=scale.tolist(),main_distance=mean_gap(original),
                      matched_distance=mean_gap(picked),assignments=len(flat),moved=int(np.count_nonzero(picked!=flat)))
    assert np.isfinite(normalized).all()
    return torch.from_numpy(picked).reshape_as(schedule),observations


def run_matching(study,data,main,plan,reference,basis):
    decision=register(study.out,main)
    if not decision["do_fit"]:
        return {}
    train,_,schedule,_,_=train_view(study,data,"main",reference,basis)
    development,_,_=study.get("development")
    from .stack import full_main
    from .references import materialize_norm

    norm=materialize_norm(main["normalization"],development.p)
    dev=full_main(study,development,reference,basis,norm,main["scale"],"development")
    standard=torch.load(study.out/"donor_main.pt",map_location="cpu",weights_only=True)
    choices,stats=matched_donors(train,schedule,standard,plan)
    path=study.out/"donor_matched.pt"
    if path.exists():
        assert torch.equal(torch.load(path,map_location="cpu",weights_only=True),choices)
    else:
        write_tensor(path,choices)
    cases=train.data.cases
    used=torch.stack((schedule.flatten(),choices.flatten()),dim=1).unique(dim=0,return_counts=True)
    table(study.out/"donor_matched.csv",[dict(recipient=i,donor=j,uses=n,fold=int(train.fold[i]),re=cases[i]["re"],
        recipient_file=cases[i]["file"],donor_file=cases[j]["file"]) for (i,j),n in zip(used[0].tolist(),used[1].tolist())])
    stats.update(path=path.name,sha256=sha(path),tensor_sha256=tensor_sha(choices),schedule=tensor_sha(schedule))
    atomic_json(study.out/"matched_donor_manifest.json",stats)
    if stats["matched_distance"]>=stats["main_distance"]:
        print("EXPLORATION SKIPPED: no reduction in observable state distance",flush=True)
        return {}
    engine=Fits(study.out,study.cache,train,dev,schedule,basis)
    fitted,prefixes,grads,beta=fit_queue(engine,"main",[decision["arm"]],choices,plan,main["beta"])
    assert not prefixes and not grads and beta==main["beta"]
    print("EXPLORATION READY",decision["arm"],stats["main_distance"],stats["matched_distance"],flush=True)
    return fitted
