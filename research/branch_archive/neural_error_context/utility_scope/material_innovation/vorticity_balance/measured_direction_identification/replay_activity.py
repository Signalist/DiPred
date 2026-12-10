"""Evaluate all fixed activity-coordinate forecasts on the previously used PIV facility."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from PIL import Image
import torch

from acquire_poitiers import CACHE, sha_file, write
from analyze_alignment import render
from episode_data import Support
from fit_coverage import records
from fit_measured_activity import OUT as MODELS, restore
from fit_measured_scope import with_columns
from issue_history_response import PureHistory
from issue_source_anchors import reference_batch
from local_context_operator import observed_features, pool, query_features
from measured_activity import MODES, activity, adapt, predict
from poitiers_panel import VELOCITY_RATIO
from replay_poitiers import ARCHIVE, FOLD, OUT as PREV
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from score_components import checked
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
ORIGINAL_ISSUER = "3f7114e6680416248eec7ed2002bd0702c4025a7cfddaa2f81ed202ba3bdd42e"
OUT = ROOT/"activity_poitiers"
ARM_NAMES = {"scale_signed":"Activity coordinates, signed","scale_motion":"Activity coordinates, motion",
             "input_only_signed":"Activity-normalized inputs","native":"Native DiPred",
             "measured_mean":"Frozen measured point","ordinary_ridge":"Ordinary ridge",
             "expanded_signed":"Physical coordinates, signed"}
REFERENCES = ("native","simple_refit","ordinary_ridge","measured_mean","expanded_signed","expanded_blank","expanded_motion")


@torch.no_grad()
def build_features(prior):
    x = prior["x"].cuda().contiguous()
    b = prior["shared"]["native"].cuda()*VELOCITY_RATIO
    h = torch.stack([s["strict_full"] for s in prior["predictions"].values()]).mean(0).cuda()*VELOCITY_RATIO
    u = prior["shared"]["strong_state_history"].cuda()*VELOCITY_RATIO
    pure = PureHistory(0)
    center = torch.cat([reference_batch(z,2,p,q,v,[pure])[0][:,0]
                        for z,p,q,v in zip(x.split(2),b.split(2),h.split(2),u.split(2))]).cuda()
    helper = Support()
    a,e = [torch.cat(r) for r in zip(*(observed_features(z,helper) for z in x.split(8)))]
    rate = torch.full((len(x),),2,dtype=torch.long,device=x.device)
    q,d = query_features(x,center,h,b,rate)
    motion = pool(torch.cat([x[:,:,t:t+4]-x[:,:,t-1:t+3] for t in (8,12,16)],dim=2))
    motion = motion*(e.square().mean(dim=2,keepdim=True).sqrt()/
                     motion.square().mean(dim=2,keepdim=True).sqrt().clamp_min(1e-8))
    design = dict(c=center,features=(a,e,q,d),motion=motion)
    return design, rate


@torch.no_grad()
def run():
    configure()
    OUT.mkdir(exist_ok=True)
    register, receipt, labeled = (ARCHIVE/key for key in ("registration.json","issue.json","target.json"))
    baseline = read_json(receipt)
    forecasts_path = CACHE/f"{sha_file(register)[:20]}-issued.pt"
    freeze = OUT/"definition.json"
    binding = dict(code=sha_file(__file__), reference=sha_file(PREV/"receipt.json"),
                   issue=sha_file(receipt), target=sha_file(labeled), protocol=sha_file(ROOT/"SCALES_PROTOCOL.md"),
                   fitted=sha_file(MODELS/"receipt.json"), fold=FOLD, model_clock=.04)
    if not freeze.exists():
        write(freeze,binding)
    locked = read_json(freeze)
    if locked["code"]==ORIGINAL_ISSUER:
        binding["code"] = ORIGINAL_ISSUER
    assert locked==binding
    assert sha_file(forecasts_path)==baseline["issued_tensor"] and not baseline["labels_read"]
    prior = torch.load(forecasts_path,map_location="cpu",weights_only=False)
    assert "y" not in prior
    design, rate = build_features(prior)
    scale = checked(MODELS,"fit_activity.csv").set_index("fold").loc[FOLD,["fast","slow"]].tolist()
    unit = design["c"].new_tensor(scale)
    outputs = {}
    model_receipt = read_json(MODELS/"receipt.json")
    for name in MODES:
        root = MODELS/f"{FOLD}/{name}"
        assert sha_file(root/"receipt.json")==model_receipt["fits"][f"{FOLD}/{name}"]
        legal = adapt(design,rate,unit,name)
        outputs[name] = predict(restore(root,480),legal)/VELOCITY_RATIO
    # Future labels are opened only after every source-fixed forecast above.
    truth = read_json(labeled)
    target_path = CACHE/f"{sha_file(register)[:20]}-labels.pt"
    assert truth["issue"]==sha_file(receipt) and truth["labels"]==sha_file(target_path)
    assert all(not r["excluded_content"] for r in truth["target_ledger"])
    final = torch.load(target_path,map_location="cpu",weights_only=True)
    batch = SimpleNamespace(rows=prior["rows"],target=final["y"],mask=final["mask"])
    rows = [dict(v,scope="poitiers_previously_used") for a,p in outputs.items()
            for v in records(batch,p,"poitiers_measured",a,0,42)]
    new = with_columns(pd.DataFrame(rows))
    old = checked(PREV,"physical_leads.csv.gz")
    old = old[old.arm.isin(REFERENCES)&old.seed.eq(42)]
    all_data = pd.concat((new,old),ignore_index=True)
    stats = []
    metrics = ("mse","first","early5","late5","dynamic","mean_field","lag1","lag4")
    for measure in metrics:
        risk = all_data.groupby(["group","file","arm"])[measure].mean().unstack("arm")
        for a in MODES:
            for b in (*REFERENCES,*MODES):
                if a!=b:
                    stats.append(dict(arm=a,reference=b,metric=measure,**boot(risk[[a,b]],gain)))
    score = pd.DataFrame(stats)
    ratio = (activity(design)/unit[1]).cpu().numpy()
    col = pd.DataFrame(batch.rows)[["file","group","origin"]]
    col = col.assign(measured_activity=activity(design).cpu().numpy(),activity_ratio=ratio)
    curves = all_data[all_data.arm.isin(ARM_NAMES)].groupby(["file","lead","arm"]).mse.mean()
    points = curves.groupby(level=["lead","arm"]).mean().unstack("arm")
    assert points.index.tolist()==list(range(1,21))
    render(points,ARM_NAMES,OUT/"poitiers")
    picture = ("poitiers_mse.png","poitiers_correction.png")
    assert all(Image.open(OUT/p).size==(1500,600) for p in picture)
    files = {"physical_leads.csv.gz":new,"paired.csv":score,"scale_ratios.csv":col,"curves.csv":points.reset_index()}
    for key,frame in files.items():
        frame.to_csv(OUT/key,index=False,compression=GZIP if key.endswith(".gz") else None)
    write(OUT/"receipt.json",dict(definition=sha_file(freeze),windows=len(batch.rows),
          new_native_denoises=0,new_confirmation_opened=0,products={p:sha_file(OUT/p) for p in (*files,*picture)}))
    print(score.query("metric=='mse'")[["arm","reference","effect_pct","file_lo","file_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    run()
