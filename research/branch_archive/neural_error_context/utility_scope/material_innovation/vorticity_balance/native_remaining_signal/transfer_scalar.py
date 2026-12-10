"""Replay one source-only diagnostic scalar on already-issued external fields."""
from pathlib import Path

import pandas as pd
import torch

from acquire import save
from acquire_poitiers import CACHE, sha_file, write
from block_utility import untiles
from external_ridge import BASE_ISSUE, BASE_TARGET, POINT_ISSUE, RELEASE, base_paths, extra_path, validate_issue
from load_signal import ROOT
from native_opportunity import direction_space, extract, tiles
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from score_external import GZIP, METRICS, measurements
from train_ridge import SEEDS

OUT=ROOT/"scalar_transfer"
SOURCE=ROOT/"block_utility"/"receipt.json"
PAIRS=(("source_scalar","frozen_history"),("source_scalar","ordinary_ridge"),
       ("source_scalar","simple_refit"),("source_scalar","strong_direct"))


def freeze():
    receipt=read_json(SOURCE)
    a=list(receipt["source_scalars"].values())
    assert len(a)==3
    stage=dict(source=sha_file(SOURCE),definition=sha_file(ROOT/"SCALAR_TRANSFER.md"),code=sha_file(__file__),
               source_coefficients=a,coefficient=sum(a)/len(a),upstream=sha_file(POINT_ISSUE),
               archive_status="already used observational transfer panel")
    lock=OUT/"definition.json"
    if lock.exists():
        assert read_json(lock)==stage
    else:
        write(lock,stage)
    return stage


@torch.no_grad()
def forecast(a):
    path,_=base_paths()
    assert validate_issue(path)["labels_read"]==0
    sidecar=read_json(POINT_ISSUE)
    assert sidecar["external_targets_read"]==0 and sidecar["upstream_issue"]==sha_file(BASE_ISSUE)
    assert sidecar["tensor"]==sha_file(extra_path()) and sidecar["weights"]==sha_file(RELEASE)
    ca=torch.load(path,map_location="cpu",weights_only=False)
    ext=torch.load(extra_path(),map_location="cpu",weights_only=False)
    assert ca["rows"]==ext["rows"]
    h=ca["shared"]["strong_state_history"].double()
    p=torch.stack([v["strict_full"] for v in ca["predictions"].values()]).mean(0).double()
    b=ca["shared"]["native"].double()
    forecasts={}
    for seed in SEEDS:
        base=ext["pred"][seed]["history_without_native"].double()
        basis=direction_space(tiles(h-base),tiles(p-base))
        d=extract(tiles(b-base),basis)
        forecasts[seed]=dict(source_scalar=(base+untiles(d)*a).float(),frozen_history=base.float())
    return dict(rows=ca["rows"],forecasts=forecasts,comparators=ca["shared"])


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    contract=freeze()
    out=CACHE/f"native-source-scalar-{sha_file(OUT/'definition.json')[:18]}.pt"
    packet=forecast(contract["coefficient"])
    save(dict(rows=packet["rows"],predictions=packet["forecasts"]),out)
    write(OUT/"issued.json",dict(definition=sha_file(OUT/"definition.json"),tensor=sha_file(out),
                                 windows=len(packet["rows"]),target_or_future_mask_reads=0,new_denoises=0))
    _, path=base_paths()
    proof=read_json(BASE_TARGET)
    assert proof["labels"]==sha_file(path) and proof["issue"]==sha_file(BASE_ISSUE)
    assert not any(v["excluded_content"] for v in proof["target_ledger"])
    actual=torch.load(path,map_location="cpu",weights_only=True)
    result=[]
    for seed, fields in packet["forecasts"].items():
        shared={s:packet["comparators"][s] for s in ("native","ordinary_ridge","simple_refit","strong_direct")}
        for name,p in dict(fields,**shared).items():
            result+=measurements(packet["rows"],name,seed,p,actual["y"],actual["mask"])
    frame=pd.DataFrame(result)
    key=["file","origin","seed","arm"]
    assert not frame.duplicated([*key,"lead"]).any() and frame.groupby(key).lead.nunique().eq(20).all()
    frame=frame.assign(first=frame.mse.where(frame.lead.eq(1)),early5=frame.mse.where(frame.lead.le(5)),
                       late5=frame.mse.where(frame.lead.ge(16)))
    frame.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    outcome=[]
    for seed,data in ((0,frame),*frame.groupby("seed")):
        for metric in METRICS:
            wide=data.groupby(["group","file","arm"])[metric].mean().unstack()
            assert len(wide)==5
            for a,b in PAIRS:
                outcome.append(dict(seed=seed,metric=metric,arm=a,reference=b,**boot(wide[[a,b]],gain)))
    scores=pd.DataFrame(outcome)
    scores.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(definition=sha_file(OUT/"definition.json"),issued=sha_file(OUT/"issued.json"),
            truth=sha_file(BASE_TARGET),rows=len(frame),products={v.name:sha_file(v) for v in OUT.glob("*.csv*")}))
    print(scores.query('seed==0 and metric=="mse"')
          [["arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    main()
