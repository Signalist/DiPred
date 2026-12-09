"""Attribute the Cartesian probe's gain using nested source-fitted linear models."""

import pandas as pd
import torch

from boundary_data import load_fold
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from gradient_features import detail, make_features, physical_inputs
from hidden_resolution import block_mean, grow
from run_gradient_probe import CACHE, HERE, OUT, RIDGE, SOURCE, TRANSFER, archive, chunks, point_scores, prepare_numeric, weights
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

WIDTH = 25
FULL = "cartesian_signed"
DESTINATION = HERE / "cartesian_attribution"


def terms(ready, y, w):
    f,_ = make_features(ready,FULL)
    x = (f-block_mean(f)) * w[:,None,None,None,None]
    n,c = x.shape[:2]
    x = x.reshape(n,c,-1)
    residual = (detail(y.cuda()-ready[0])*w[:,None,None,None,None]).reshape(n,2,-1)
    return ((x@x.transpose(1,2)).sum(0).double(), (x@residual.transpose(1,2)).sum(0).double())


def maps(dimension, device):
    base = torch.eye(dimension,device=device,dtype=torch.float64)
    assert base.shape[0] == 3 * WIDTH
    candidates = {
        "full_cartesian": tuple(range(12)),
        "without_auxiliary": (0,1,2,3,4),
        "without_native_query": (0,1,2,4),
        "without_forecast_queries": (0,1,2),
        "observed_level_trend": (0,1),
    }
    changes = {}
    for name, groups in candidates.items():
        keep = [0,*[1+2*i+j for i in groups for j in (0,1)]]
        if name!="full_cartesian":
            keep.remove(0)
        else:
            assert len(keep)==WIDTH
        changes[name] = base[:,[t*WIDTH+k for t in range(3) for k in keep]]
    cols = [base[:,t*WIDTH+k]+base[:,t*WIDTH+k+4] for t in range(3) for k in (1,2)]
    changes["anchor_only"] = torch.stack(cols,1)
    return changes


def regress(fold, measured, numeric, target):
    gram = torch.zeros((3*WIDTH,3*WIDTH),device="cuda",dtype=torch.float64)
    rhs = torch.zeros_like(gram[:,:2])
    for view,y,a in (measured,(numeric,target,None)):
        w = weights(view["rows"])
        for idx, block in chunks(view):
            p = prepare_numeric(block,block["hidden"],fold) if a is None else physical_inputs(
                block,{k:v[idx] for k,v in a.items()})
            covariance,response = terms(p,y[idx],w[idx])
            gram.add_(covariance)
            rhs.add_(response)
    system = gram+RIDGE*gram.diag().mean()*torch.eye(len(gram),device=gram.device)
    model = {}
    for name,t in maps(len(gram),gram.device).items():
        model[name] = (t@torch.linalg.solve(t.T@system@t,t.T@rhs)).T.float().cpu()
    return model


def evaluate(ready, model):
    q,_ = make_features(ready,FULL)
    p = ready[0]
    return {name:(p+grow((v-block_mean(v)),2)).cpu()
            for name,c in model.items() for v in [torch.einsum("dc,ncthw->ndthw",c.to(q),q)]}


def run():
    setup()
    torch.set_num_threads(4)
    prior = trusted(OUT,"physical_leads.csv.gz")
    trusted(SOURCE,"files.csv")
    registration = pd.read_csv(SOURCE/"files.csv")
    note = trusted(TRANSFER,"registration.csv")
    observed = torch.load(archive(note,"packet_file","packet_sha256"),map_location="cpu",weights_only=True)
    label_file = archive(note,"targets_file","targets_sha256")
    DESTINATION.mkdir(exist_ok=True)
    proofs = []
    maximum_replay_error = 0.0
    for row in registration.itertuples(index=False):
        j = int(row.fold)
        source = row._asdict()
        n = torch.load(archive(source,"file","data"),map_location="cpu",weights_only=True)
        ny = torch.load(archive(source,"targets","label_sha256"),map_location="cpu",weights_only=True)
        measured,_ = load_fold(j)
        coeff = regress(j,measured["fitting"],n,ny)
        old_path = OUT/str(j)
        trusted(old_path,"probe.pt")
        full = torch.load(old_path/"probe.pt",map_location="cpu",weights_only=True)[FULL]
        torch.testing.assert_close(coeff["full_cartesian"],full,atol=3e-5,rtol=2e-4)
        folder = DESTINATION/str(j)
        folder.mkdir(exist_ok=True)
        torch.save(coeff,folder/"coefficients.pt")
        obs,_,aux = measured["held"]
        panels = {"measured_original":(obs,aux)}
        for tag,rec in observed.items():
            k,scope = tag.split("/")
            if int(k)==j:
                panels[scope] = ({**rec,"hidden":rec["direct"]},None)
        predicted = {}
        for scope,(f,a) in panels.items():
            parts = []
            for idx,b in chunks(f):
                inputs = prepare_numeric(b,b["hidden"],j) if a is None else physical_inputs(
                    b,{k:v[idx] for k,v in a.items()})
                estimate = evaluate(inputs,coeff)
                replay = evaluate(inputs,{"original":full})["original"]
                difference = (estimate["full_cartesian"]-replay).abs().max().item()
                assert difference < 1.2e-5
                maximum_replay_error = max(maximum_replay_error,difference)
                estimate["full_cartesian"] = replay
                parts.append(estimate)
            predicted[scope] = {name:torch.cat([p[name] for p in parts]) for name in coeff}
        p = CACHE/f"gradient-cartesian-ablation-{j}.pt"
        torch.save(predicted,p)
        proof = dict(fold=j,issue=p.name,issue_sha256=filestamp(p))
        save(folder,**proof)
        proofs.append(proof)
        print("Cartesian query ablations issued for fold",j,flush=True)
    numerical = torch.load(label_file,map_location="cpu",weights_only=True)
    reported = []
    for note in proofs:
        j = note["fold"]
        measured,_ = load_fold(j)
        forecasts = torch.load(archive(note,"issue","issue_sha256"),map_location="cpu",weights_only=True)
        for scope,rows in forecasts.items():
            if scope=="measured_original":
                p,y,_ = measured["held"]
                ref = p["hidden"]
            else:
                key=f"{j}/{scope}"
                p,y = observed[key],numerical[key]
                ref = p["direct"]
            reported.append(point_scores(p,y,ref,{"reference":ref,**rows},scope,j))
    data = pd.concat(reported,ignore_index=True)
    metrics = ("mse","dynamic","lag1","lag4","energy","alignment","utility")
    results,physical=[],[]
    for scope,group in data.groupby("scope"):
        z=files(group,["arm"],metrics)
        physical.append(z.groupby("arm").mean().reset_index().assign(scope=scope))
        for m in metrics[:4]:
            risk=z[m].unstack("arm")
            for name in risk.columns:
                for reference in ("reference","full_cartesian","without_auxiliary"):
                    if name!=reference:
                        results.append(dict(scope=scope,metric=m,arm=name,reference=reference,
                                            **boot(risk[[name,reference]],gain)))
    data.to_csv(DESTINATION/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(results).to_csv(DESTINATION/"paired.csv",index=False)
    pd.concat(physical,ignore_index=True).to_csv(DESTINATION/"absolute.csv",index=False)
    save(DESTINATION, code=filestamp(__file__), protocol=filestamp(HERE/"CARTESIAN_PROTOCOL.md"),
         parent_probe=prior["products"]["physical_leads.csv.gz"], regressed_folds=len(proofs),
         maximum_full_field_replay_error=maximum_replay_error,
         new_confirmation_opened=0, new_native_denoises=0)
    print(pd.DataFrame(results).query('metric=="mse" and reference=="reference"').pivot(
        index="scope",columns="arm",values="effect_pct").to_string(),flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        run()
