"""Replay the fixed field-blend comparator with one shared Native issuance."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
PIV=HERE.parent/"mixed_piv_state"
KNOWN=HERE/"specialist_envelope"
FOLD=3


def run_stage(stage,*argv,measured=False):
    env=PIV/"measured_archive_env.sh" if measured else HERE/"env.sh"
    program='source "$1" && shift && exec python "$@"'
    subprocess.run(["bash","-c",program,"shared-issue",str(env),str(Path(__file__).resolve()),stage,
                    *(str(v) for v in argv)],check=True)


def issue(input_path,bundle_path,rate,seed):
    from acquire_poitiers import sha_file
    from episode_data import Support
    from fit_measured_scope import OUT as MEASURED_FIT
    from fit_operator import predict,restore
    from issue_history_response import PureHistory
    from issue_prospective_band import Forecaster,TIMES
    from issue_source_anchors import reference_batch
    from local_context_operator import CUTS,SCALE,observed_features,pool,query_features
    from train_prefix import configure

    configure()
    torch.set_num_threads(4)
    x=torch.load(input_path,map_location="cpu",weights_only=True)
    if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or not len(x) or not x.isfinite().all():
        raise ValueError("Expected finite [N,2,20,32,64] velocity observations.")
    x=x.float().cuda().contiguous()
    forecaster=Forecaster()
    shared,other=forecaster(x,rate)
    engine=forecaster.spatial.engine
    assert engine.steps==TIMES and engine.reference.denoises==4*len(x)
    b,u=(shared[k].cuda() for k in ("native","strong_state_history"))
    h=torch.stack([v["strict_full"] for v in other.values()]).mean(0).cuda()
    center=reference_batch(x,rate,b,h,u,[PureHistory(0)])[0][:,0].cuda()
    a,e=observed_features(x,Support())
    q,d=query_features(x,center,h,b,x.new_full((len(x),),rate))
    motion=torch.cat([x[:,:,t:t+4]-x[:,:,t-1:t+3] for t in CUTS],dim=2)
    coarse=pool(motion)/SCALE
    update=coarse*(e.square().mean(dim=2,keepdim=True).sqrt()/coarse.square().mean(dim=2,keepdim=True).sqrt().clamp_min(1e-8))
    rms=e.square().mean(dim=2,keepdim=True).sqrt()
    m=coarse.square().mean(dim=2,keepdim=True).sqrt()
    torch.testing.assert_close(update.square().mean(dim=2,keepdim=True).sqrt()[m>1e-8],rms[m>1e-8],atol=4e-5,rtol=3e-4)
    scope=MEASURED_FIT/str(seed)
    ck=scope/str(FOLD)/"expanded_motion"
    manifest=json.loads((scope/"receipt.json").read_text())
    assert sha_file(ck/"receipt.json")==manifest["fits"][f"{FOLD}/expanded_motion"]
    result=predict(restore(ck,480),dict(c=center,features=(a,update,q,d)),list(range(len(x))),"solve_aligned")
    assert result.shape==x.shape and result.isfinite().all()
    bundle={"x":x.cpu(),"b":shared["native"],"v":shared["strong_direct"],"simple":shared["simple_refit"],
            "motion_specialist":result.cpu(),"native_denoises":int(engine.reference.denoises),
            "native_steps":list(engine.steps),"measured_weights":sha_file(ck/"step480.pt")}
    torch.save(bundle,bundle_path)


def finish(bundle_path,output_path,rate,seed):
    import pandas as pd

    from fit_conditional_writes import OUT as ADDITIVE,predict
    from fit_dynamic import setup
    from kinematics_data import digest
    from piv_bridge import common,frozen_io_tag
    from split_field_net import inputs

    setup()
    issue_=torch.load(bundle_path,map_location="cpu",weights_only=True)
    count=len(issue_["x"])
    assert issue_["native_denoises"]==4*count and issue_["native_steps"]==[99,66,33,0]
    raw=common(pd.DataFrame({"rate":[rate]*count}),{k:issue_[k] for k in ("x","b","v","simple")})
    z=frozen_io_tag(raw)[str(FOLD)]
    p=inputs(raw["x"],raw["signed"],raw["rate"],z["h"],raw["native"],z["h"],z["centre"])
    file=ADDITIVE/str(seed)/str(FOLD)/"local_additive"/"step1440.pt"
    corrected,_,_=predict(p,"local_additive",file)
    corrected=corrected.cpu()
    measured=issue_["motion_specialist"]
    avg=(corrected+measured)*.5
    assert avg.shape==issue_["x"].shape and avg.isfinite().all()
    answer=dict(forecast=avg,native=issue_["b"],native_additive=corrected,motion_specialist=measured,
                measured_weights=issue_["measured_weights"],additive_weights=digest(file),
                native_denoises=issue_["native_denoises"],native_steps=issue_["native_steps"])
    with Path(output_path).open("xb") as file:
        torch.save(answer,file)


def combined(input_path,output_path,rate,seed):
    if Path(output_path).exists():
        raise FileExistsError(output_path)
    with tempfile.TemporaryDirectory(prefix="dipred-shared-both-") as tmp:
        intermediate=Path(tmp)/"one_native_issue.pt"
        run_stage("issue",input_path,intermediate,rate,seed,measured=True)
        run_stage("finish",intermediate,output_path,rate,seed)


def smoke_input(output_path,rate,seed):
    from dataset_v5 import LOCAL
    from fit_conditional_writes import OUT as ADDITIVE,predict
    from fit_dynamic import setup
    from fit_mixed_piv import subset
    from fit_phase import trusted
    from kinematics_data import digest
    from piv_bridge import CACHE,OUT as BRIDGE,SPLITS,loaded_bridge
    import pandas as pd

    setup()
    seal=trusted(BRIDGE,"roster.csv.gz")
    blob=CACHE/seal["cache"]
    assert digest(blob)==seal["cache_sha256"]
    archive=torch.load(blob,map_location="cpu",weights_only=True)["raw"]
    rows,features,_,_,_=loaded_bridge(FOLD)
    j=int(rows.index[rows.panel.eq("measured_expanded")&rows.group.isin(SPLITS[FOLD])&rows.rate.eq(rate)][0])
    here=Path(output_path)
    torch.save(archive["x"][j:j+1],here/"observed.pt")
    old=ADDITIVE/str(seed)/str(FOLD)/"local_additive"/"step1440.pt"
    corrector,_,_=predict(subset(features,[j]),"local_additive",old)
    ledger=json.loads((KNOWN/"export.json").read_text())
    check=LOCAL/"mixed_piv_state"/ledger["cache"]
    assert digest(check)==ledger["sha256"] and digest(KNOWN/"specialist_roster.csv")==ledger["roster"]
    meta=pd.read_csv(KNOWN/"specialist_roster.csv")
    r=rows.iloc[j]
    i=meta.index[meta.seed.eq(seed)&meta.scope.eq("measured_expanded")&meta.file.eq(r.file)&meta.origin.eq(r.origin)&meta.rate.eq(rate)]
    assert len(i)==1
    specialist=torch.load(check,map_location="cpu",weights_only=True)[i.to_numpy()]
    torch.save(dict(native_additive=corrector.cpu(),motion_specialist=specialist,native=archive["native"][j:j+1],
                    observation_hash=r.input_sha256,scope="previously_used_measured_expanded",rate=rate),
               here/"reference.pt")


def smoke(path,seed):
    report=[]
    for rate in (1,2):
        with tempfile.TemporaryDirectory(prefix="dipred-shared-smoke-") as tmp:
            tmp=Path(tmp)
            run_stage("smoke-input",tmp,rate,seed)
            combined(tmp/"observed.pt",tmp/"forecast.pt",rate,seed)
            got=torch.load(tmp/"forecast.pt",map_location="cpu",weights_only=True)
            expected=torch.load(tmp/"reference.pt",map_location="cpu",weights_only=True)
            assert got["native_denoises"]==4 and got["native_steps"]==[99,66,33,0]
            gaps={}
            for k in ("native","native_additive","motion_specialist"):
                error=(got[k]-expected[k]).square().mean().sqrt().item()
                assert error<2.5e-4,(k,rate,error)
                gaps[k]=error
            final=(got["forecast"]-(expected["native_additive"]+expected["motion_specialist"])*.5).square().mean().sqrt().item()
            assert final<2.5e-4
            report.append(dict(rate=rate,scope=expected["scope"],observation_hash=expected["observation_hash"],
                               component_rms_m_per_s=gaps,forecast_rms_m_per_s=final,
                               native_denoises=4,native_steps=got["native_steps"],
                               weights=[got["additive_weights"],got["measured_weights"]]))
    Path(path).write_text(json.dumps(dict(seed=seed,unchanged_single_native=True,observed_only=True,used_future=False,
                    fixed_fold=FOLD,windows=report,new_native_denoises=8,new_confirmation_opened=0),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("run","issue","finish","smoke-input","smoke"))
    p.add_argument("paths",nargs="+")
    x=p.parse_args()
    if x.action=="smoke":
        out,seed=x.paths
        smoke(out,int(seed))
    elif x.action=="smoke-input":
        out,rate,seed=x.paths
        smoke_input(out,int(rate),int(seed))
    else:
        a,b,rate,seed=x.paths
        {"run":combined,"issue":issue,"finish":finish}[x.action](a,b,int(rate),int(seed))
