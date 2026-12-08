"""Use opened targets to test whether masked decoder capacity limits old-facility transfer."""

from types import SimpleNamespace

import pandas as pd
import torch

from acquire_poitiers import CACHE,sha_file,write
from audit_decoder_ceiling import as_frames,dot,frame_project,interpolate,transpose
from diagnose_poitiers_routing import legal_inputs
from fit_clock import CONDITIONED,ROOT
from fit_coverage import records
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from issue_conditioned import ContextIssuer
from poitiers_panel import VELOCITY_RATIO
from replay_hidden_poitiers import ARCHIVE,OUT as HIDDEN,capture,get_observed
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from score_external import GZIP
from train_prefix import configure

ITERATIONS = 200
RIDGE = 1e-7


def solve(target,projection,mask,shape):
    def forward(x):
        return projection(interpolate(x,target.shape[-2:]))*mask

    def adjoint(x):
        return transpose(projection(x*mask),shape)

    b = adjoint(target)
    x = torch.zeros_like(b)
    r,d = b.clone(),b.clone()
    rho = dot(r,r)
    baseline = rho.clamp_min(1e-24)
    for _ in range(ITERATIONS):
        u = adjoint(forward(d)) + RIDGE*d
        alpha = torch.where(rho>baseline*1e-22,rho/dot(d,u).clamp_min(1e-48),0)
        x += alpha*d
        r -= alpha*u
        after = dot(r,r)
        d = r + d*(after/rho.clamp_min(1e-48))
        rho = after
    answer = projection(interpolate(x,target.shape[-2:]))
    error = adjoint(forward(x)-target)+RIDGE*x
    return answer,(dot(error,error)/baseline).sqrt().flatten()


@torch.inference_mode()
def run():
    observed,tag,identity = get_observed()
    assert (HIDDEN/"capture.json").is_file()
    data = capture(observed,tag,identity)
    engine = ContextIssuer(0,("expert_aligned",))
    legal = legal_inputs(observed,data,engine)
    issued = engine.fields_and_context(legal)["expert_aligned"]/VELOCITY_RATIO
    base = legal.centers[:,0].cpu()/VELOCITY_RATIO
    vec_a = legal.direction.cpu()/VELOCITY_RATIO
    vec_b = (legal.native-legal.centers[:,1]).cpu()/VELOCITY_RATIO
    out = ROOT/"facility_ceiling"
    out.mkdir(exist_ok=True)
    write(out/"prefit.json",dict(source=identity,code=sha_file(__file__),frozen=engine.forecast_weights,
                                 cache=sha_file(HIDDEN/"capture.json"),future_labels_read=0,
                                 reference="projected grid least squares with original spatial evaluation masks"))
    target = ARCHIVE/"target.json"
    proof = read_json(target)
    labels = CACHE/f"{tag}-labels.pt"
    assert sha_file(labels)==proof["labels"] and proof["issue"]==identity
    assert not any(row["excluded_content"] for row in proof["target_ledger"])
    actual = torch.load(labels,map_location="cpu",weights_only=True)
    truth = as_frames((actual["y"]-base).cuda())
    d1,d2 = (as_frames(x.cuda()) for x in (vec_a,vec_b))
    valid = actual["mask"].flatten(0,1).cuda()[:,None]
    truth = torch.where(valid,truth,0)
    sections = {}
    residual_checks = {}
    for name,size in (("coarse_grid_ceiling",(8,16)),("fine_grid_ceiling",(16,32))):
        solved,defects = [],[]
        for idx in torch.arange(len(truth),device=truth.device).split(80):
            projection = frame_project(d1[idx],d2[idx])
            value,error = solve(truth[idx],projection,valid[idx],size)
            assert torch.isfinite(error).all()
            assert ((truth[idx]-value*valid[idx]).square().sum((1,2,3)) <=
                    truth[idx].square().sum((1,2,3))+1e-8).all()
            solved.append(value.cpu())
            defects.append(error.cpu())
        residual_checks[name] = torch.cat(defects)
        delta = torch.cat(solved).unflatten(0,(len(base),20)).transpose(1,2).float()
        sections[name] = base+delta
        print(name,"relative normal residual p99",float(residual_checks[name].quantile(.99)),flush=True)
    panel = SimpleNamespace(rows=observed["rows"],target=actual["y"],mask=actual["mask"])
    frames = dict(issued=issued,frozen=base,**sections)
    rows = [dict(r,scope="poitiers_dev_ceiling") for arm,u in frames.items()
            for r in records(panel,u,"poitiers_measured",arm,0,42)]
    physical = with_columns(pd.DataFrame(rows))
    physical.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame({name:r.numpy() for name,r in residual_checks.items()}).to_csv(out/"normal_equation.csv",index=False)
    grouped = physical.groupby(["group","file","arm"]).mse.mean().unstack()
    summary = [dict(arm=arm,**boot(grouped[[arm,"frozen"]],gain)) for arm in ("issued",*sections)]
    result = pd.DataFrame(summary)
    result.to_csv(out/"paired.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),target=sha_file(target),
                 truth_assisted=True,iterations=ITERATIONS,ridge=RIDGE,
                 new_native_denoises=0,new_confirmation_opened=0)
    print(result.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run()
