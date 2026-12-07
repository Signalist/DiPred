"""Stress-test the measured corrector on the previously opened masked PIV facility."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from PIL import Image
import torch

from acquire_poitiers import CACHE, sha_file, write
from analyze_alignment import render
from episode_data import Support
from fit_coverage import records
from fit_measured_scope import OUT as FIT, SEEDS, with_columns
from fit_operator import predict, restore
from issue_history_response import PureHistory
from issue_source_anchors import reference_batch
from local_context_operator import observed_features, pool, query_features
from poitiers_panel import VELOCITY_RATIO
from regime_data import CENTER, HISTORY
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "poitiers_replay"
ARCHIVE = ROOT.parent / "independent_cylinder"
FOLD = 3
ARMS = ("expanded_signed","expanded_blank","expanded_motion","expanded_mispaired")
REFERENCES = ("native","simple_refit","ordinary_ridge","strong_state_history",CENTER,HISTORY,"measured_mean","measured_zero_mean")
LABELS = {"native":"Native DiPred","measured_mean":"Frozen measured point","ordinary_ridge":"Ordinary ridge",
          "expanded_signed":"Signed measured correction","expanded_motion":"Equal-energy motion","expanded_blank":"Masked errors"}


@torch.no_grad()
def run():
    configure()
    torch.set_num_threads(4)
    registration = ARCHIVE/"registration.json"
    folded = sha_file(registration)[:20]
    issue = ARCHIVE/"issue.json"
    label = ARCHIVE/"target.json"
    refs = read_json(issue)
    intake = CACHE/f"{folded}-issued.pt"
    assert refs["issued_tensor"]==sha_file(intake) and refs["native_denoises"]==4*refs["windows"]==140
    raw = torch.load(intake,map_location="cpu",weights_only=False)
    assert "y" not in raw and refs["labels_read"]==0
    choices = {str(s):sha_file(FIT/str(s)/"receipt.json") for s in SEEDS}
    OUT.mkdir(parents=True,exist_ok=True)
    launch = OUT/"frozen.json"
    config = dict(code=sha_file(__file__),protocol=sha_file(ROOT/"POITIERS_REPLAY_PROTOCOL.md"),
                  anchors=sha_file(ROOT/"issue_source_anchors.py"), calibration_fold=FOLD, rate=2,
                  case_registration=sha_file(registration), cached_backbone=sha_file(issue), weights=choices,
                  measured_velocity_ratio=VELOCITY_RATIO)
    if launch.exists():
        assert read_json(launch)==config
    else:
        write(launch,config)
    h, v = (torch.stack([raw["predictions"][str(s)][k] for s in SEEDS]).mean(0) for k in ("strict_full","full"))
    x = raw["x"].cuda().contiguous()
    scaled = lambda z:z.cuda()*VELOCITY_RATIO
    b,h,u = (scaled(z) for z in (raw["shared"]["native"],h,raw["shared"]["strong_state_history"]))
    anchor = PureHistory(0)
    cases = []
    for x0,b0,h0,u0 in zip(*(t.split(2) for t in (x,b,h,u))):
        cases.append(reference_batch(x0,2,b0,h0,u0,[anchor])[0])
    fixed,zero = torch.cat(cases,dim=0).cuda().unbind(1)
    helper = Support()
    a,e = (torch.cat(t) for t in zip(*(observed_features(z,helper) for z in x.split(8))))
    q,d = query_features(x,fixed,h,b,x.new_full((len(x),),2))
    current = dict(c=fixed,features=(a,e,q,d))
    alt = torch.cat([x[:,:,t:t+4]-x[:,:,t-1:t+3] for t in (8,12,16)],dim=2)
    motion = pool(alt)
    motion = motion*(e.square().mean(dim=2,keepdim=True).sqrt()/motion.square().mean(dim=2,keepdim=True).sqrt().clamp_min(1e-8))
    forecasts = []
    for name,result in raw["shared"].items():
        if name in REFERENCES:
            forecasts.append((42,name,result))
    forecasts.extend(((42,CENTER,v),(42,HISTORY,h.cpu()/VELOCITY_RATIO),
                      (42,"measured_mean",fixed.cpu()/VELOCITY_RATIO),(42,"measured_zero_mean",zero.cpu()/VELOCITY_RATIO)))
    for seed in SEEDS:
        source=FIT/str(seed)
        receipt=read_json(source/"receipt.json")
        for arm in ARMS:
            name=f"{FOLD}/{arm}"
            loc=source/name
            assert sha_file(loc/"receipt.json")==receipt["fits"][name]
            mode="solve_blank" if arm=="expanded_blank" else "solve_aligned"
            support = motion if arm=="expanded_motion" else e.roll(4,dims=2) if arm=="expanded_mispaired" else e
            features=dict(current,features=(a,support,q,d))
            result=predict(restore(loc,480),features,list(range(len(x))),mode)/VELOCITY_RATIO
            forecasts.append((seed,arm,result))
    truth_cache=CACHE/f"{folded}-labels.pt"
    checks=read_json(label)
    assert checks["issue"]==sha_file(issue) and checks["labels"]==sha_file(truth_cache)
    targets=torch.load(truth_cache,map_location="cpu",weights_only=True)
    rows=raw["rows"]
    assert len(rows)==35 and all(not v["excluded_content"] for v in checks["target_ledger"])
    m=SimpleNamespace(rows=rows,target=targets["y"],mask=targets["mask"])
    parts = []
    for seed,arm,result in forecasts:
        parts.extend(dict(r,scope="poitiers_previously_used") for r in records(m,result,"poitiers_measured",arm,0,seed))
    data=with_columns(pd.DataFrame(parts))
    key=["scope","file","origin","seed","arm"]
    assert not data.duplicated(key+["lead"]).any() and data.groupby(key).lead.nunique().eq(20).all()
    physical=OUT/"physical_leads.csv.gz"
    data.to_csv(physical,index=False,compression=GZIP)
    result=[]
    for metric in ("mse","first","early5","late5","dynamic","mean_field","lag1","lag4"):
        q=data.groupby(["group","file","arm"])[metric].mean().unstack("arm")
        for a in ARMS:
            for refer in (*REFERENCES,"expanded_blank","expanded_motion","expanded_mispaired"):
                if a==refer:
                    continue
                result.append(dict(arm=a,reference=refer,metric=metric,**boot(q[[a,refer]],gain)))
    stats=pd.DataFrame(result)
    table=OUT/"paired.csv"
    stats.to_csv(table,index=False)
    q=data[data.arm.isin(LABELS)].groupby(["file","arm","lead"]).mse.mean()
    values=q.groupby(level=["lead","arm"]).mean().unstack("arm")
    assert values.index.tolist()==list(range(1,21))
    render(values,LABELS,OUT/"poitiers")
    curves=OUT/"curves.csv"
    values.to_csv(curves)
    images=sorted(OUT.glob("*.png"))
    assert len(images)==2 and all(Image.open(z).size==(1500,600) for z in images)
    write(OUT/"receipt.json",dict(definition=sha_file(launch),target=sha_file(label),new_native_denoises=0,
          new_confirmation_opened=0,products={f.name:sha_file(f) for f in (*images,table,physical,curves)}))
    print(stats.query("metric=='mse' & arm=='expanded_signed'").round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
