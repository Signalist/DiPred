"""Stress-test the source-frozen first residual against the used external PIV facility."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from PIL import Image
import torch

from acquire_poitiers import CACHE,sha_file,write
from analyze_alignment import render
from fit_coverage import records
from fit_initial_seed import OUT as SEEDS,restore,prediction
from fit_measured_scope import SEEDS as TRAINING_SEEDS,with_columns,format_inputs
from fit_middle_coverage import OUT as MOTION
import fit_operator
import frame_reference
from initial_inputs import ROOT
from initial_seed import features
from poitiers_panel import VELOCITY_RATIO
from regime_data import HISTORY
from replay_activity import build_features
from replay_poitiers import ARCHIVE,FOLD
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from score_components import checked
from score_external import GZIP
from score_frame_reference import OUT as COEFFICIENTS
from train_prefix import configure

OUT=ROOT/"poitiers"
MOTION_ARM="mixed_direct_motion"
METHODS=("seed_signed","seed_mispaired","seed_motion","seed_blank","seed_history_query")
REFERENCES=("ordinary_ridge","native","simple_refit","fixed_motion","frame_coefficients","frame_coefficients_zero_mean")
NAMES={"native":"Native DiPred","ordinary_ridge":"Ordinary ridge","fixed_motion":"Frozen direct motion",
       "seed_signed":"Learned first residual","seed_motion":"Matched motion seed",
       "frame_coefficients":"Source coefficient reference","frame_coefficients_zero_mean":"Zero-mean reference"}


@torch.no_grad()
def run():
    configure()
    OUT.mkdir(exist_ok=True)
    reg,issued,future=(ARCHIVE/key for key in ("registration.json","issue.json","target.json"))
    native=read_json(issued)
    tag=sha_file(reg)[:20]
    cache=CACHE/f"{tag}-issued.pt"
    assert native["issued_tensor"]==sha_file(cache) and not native["labels_read"]
    raw=torch.load(cache,map_location="cpu",weights_only=False)
    assert "y" not in raw
    model_receipt=read_json(MOTION/"receipt.json")
    leg=f"{FOLD}/{MOTION_ARM}"
    point=MOTION/leg
    assert sha_file(point/"receipt.json")==model_receipt["fits"][leg]
    spec=OUT/"definition.json"
    note=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"EXTERNAL_PROTOCOL.md"),forecast=sha_file(issued),
              future=sha_file(future),motion=sha_file(MOTION/"receipt.json"),physical_ratio=VELOCITY_RATIO,
              coefficient=sha_file(COEFFICIENTS/"receipt.json"),fold=FOLD,
              models={str(s):sha_file(SEEDS/str(s)/"receipt.json") for s in TRAINING_SEEDS})
    if not spec.exists():
        write(spec,note)
    assert read_json(spec)==note
    part,rates=build_features(raw)
    b=raw["shared"]["native"].cuda()*VELOCITY_RATIO
    history=torch.stack([raw["predictions"][str(s)]["strict_full"] for s in TRAINING_SEEDS]).mean(0).cuda()*VELOCITY_RATIO
    part.update(refs={"native":b,HISTORY:history},rows=pd.DataFrame(dict(rate=rates.cpu().numpy())))
    x=raw["x"].cuda().contiguous()
    backup=fit_operator.predict(fit_operator.restore(point,480),format_inputs(part,"motion"),
                                 list(range(len(x))),"solve_aligned").cuda()
    q=features(part,x,backup,27890+FOLD)
    forecasts=[(42,a,raw["shared"][a]) for a in REFERENCES[:3]]
    forecasts.append((42,"fixed_motion",backup.cpu()/VELOCITY_RATIO))
    axis=frame_reference.fields(part,x,backup)
    ramp=checked(COEFFICIENTS,"coefficients.csv")
    for arm in REFERENCES[-2:]:
        use=ramp[ramp.fold.eq(FOLD)&ramp.arm.eq(arm)].sort_values(["rate","lead"])
        coeff=x.new_tensor([ast.literal_eval(v) for v in use.weights]).reshape(2,20,4)
        detail=frame_reference.predict(axis,coeff,rates,arm.endswith("_zero_mean"))
        forecasts.append((42,arm,(backup+detail).cpu()/VELOCITY_RATIO))
    for seed in TRAINING_SEEDS:
        paths=SEEDS/str(seed)
        receipt=read_json(paths/"receipt.json")
        for arm in METHODS:
            folder=paths/f"{FOLD}/{arm}"
            assert sha_file(folder/"receipt.json")==receipt["fits"][f"{FOLD}/{arm}"]
            estimated=prediction(restore(folder,480),q,arm)
            result=backup.cpu().clone()
            result[:,:,0]+=estimated
            forecasts.append((seed,arm,result/VELOCITY_RATIO))
    marks=read_json(future)
    labels=CACHE/f"{tag}-labels.pt"
    assert marks["labels"]==sha_file(labels) and marks["issue"]==sha_file(issued)
    assert all(not v["excluded_content"] for v in marks["target_ledger"])
    end=torch.load(labels,map_location="cpu",weights_only=True)
    bundle=SimpleNamespace(rows=raw["rows"],target=end["y"],mask=end["mask"])
    raw_rows=[dict(z,scope="poitiers_previously_used") for seed,arm,source in forecasts
              for z in records(bundle,source,"poitiers_measured",arm,0,seed)]
    table=with_columns(pd.DataFrame(raw_rows))
    assert table.groupby(["file","origin","arm","seed"]).lead.nunique().eq(20).all()
    result=[]
    for metric in ("mse","first","early5","late5","dynamic","mean_field","lag1","lag4"):
        group=table.groupby(["group","file","arm"])[metric].mean().unstack("arm")
        for a in (*METHODS,"frame_coefficients","frame_coefficients_zero_mean"):
            for b in (*REFERENCES,"seed_motion","seed_mispaired"):
                if a!=b:
                    result.append(dict(arm=a,reference=b,metric=metric,**boot(group[[a,b]],gain)))
    result=pd.DataFrame(result)
    curves=table[table.arm.isin(NAMES)].groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
    assert curves.index.tolist()==list(range(1,21))
    render(curves,NAMES,OUT/"poitiers")
    charts=("poitiers_mse.png","poitiers_correction.png")
    assert all(Image.open(OUT/k).size==(1500,600) for k in charts)
    files={"physical_leads.csv.gz":table,"paired.csv":result,"curves.csv":curves.reset_index()}
    for name,value in files.items():
        value.to_csv(OUT/name,index=False,compression=GZIP if name.endswith(".gz") else None)
    write(OUT/"receipt.json",dict(definition=sha_file(spec),windows=len(bundle.rows),
          new_native_denoises=0,new_confirmation_opened=0,products={k:sha_file(OUT/k) for k in (*files,*charts)}))
    print(result.query("arm=='seed_signed'&metric in ['mse','first']")[
        ["metric","arm","reference","effect_pct","file_lo","file_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    run()
