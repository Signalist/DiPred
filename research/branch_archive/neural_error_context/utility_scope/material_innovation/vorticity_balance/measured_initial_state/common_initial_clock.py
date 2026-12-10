"""Check the learned initial residual at a physical instant shared by both observed clocks."""

import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file,write
from fit_initial_seed import OUT as METHODS,restore,prediction
from fit_measured_scope import SEEDS
from initial_inputs import ROOT,KEYS,fields,fold,observed,sources
from initial_seed import features
from issue_nested_motion import OUT as ANCHOR
from run_innovations import read_json
from sampling_context.score_context import boot,gain

OUT=ROOT/"common_clock"


@torch.no_grad()
def run():
    p,groups,middle,data=sources()
    source=fields((*p.values(),middle))
    receipt=read_json(ANCHOR/"receipt.json")
    path=CACHE/receipt["cache"]
    assert sha_file(path)==receipt["cache_sha256"] and not receipt["future_targets_in_cache"]
    fields_ready=torch.load(path,map_location="cpu",weights_only=True)
    raw=[]
    for f,group in enumerate(groups):
        _,_,_,_,legal,_,scope=fold(p,group,middle,f)
        point=fields_ready["folds"][f]
        assert point["outer_rows"]==legal["rows"][KEYS].to_dict("records")
        fixed=point["outer"]
        x=observed(legal,source)
        layout=features(legal,x,fixed.cuda(),27890+f)
        pairs=legal["rows"].reset_index().pivot(index=["file","boundary"],columns="rate",values="index")
        assert pairs.shape[1]==2 and not pairs.isna().any().any()
        fast,slow=(pairs[r].tolist() for r in (1,2))
        y=legal["y"].cpu()
        assert torch.equal(y[fast,:,1],y[slow,:,0]) and torch.equal(x[fast,:,-1],x[slow,:,-1])
        wanted=y[fast,:,1]
        for seed in SEEDS:
            root=METHODS/str(seed)
            note=read_json(root/"receipt.json")
            streams={"fast_fixed":fixed[fast,:,1],"slow_fixed":fixed[slow,:,0]}
            for arm in ("seed_signed","seed_motion"):
                tag=f"{f}/{arm}"
                folder=root/tag
                assert sha_file(folder/"receipt.json")==note["fits"][tag]
                initial=prediction(restore(folder,480),layout,arm)
                streams[f"fast_persist_{arm}"]=fixed[fast,:,1]+initial[fast]
                streams[f"slow_first_{arm}"]=fixed[slow,:,0]+initial[slow]
            for label,forecast in streams.items():
                score=(forecast-wanted).square().mean(dim=(1,2,3)).tolist()
                raw.extend(dict(scope=scope,seed=seed,fold=f,arm=label,physical_time_s=.04,
                                file=legal["rows"].iloc[j].file,group=int(legal["rows"].iloc[j].group),
                                boundary=int(legal["rows"].iloc[j].boundary),mse=e) for j,e in zip(fast,score))
    OUT.mkdir(exist_ok=True)
    q=pd.DataFrame(raw)
    csvs=(OUT/"same_target.csv",OUT/"paired.csv")
    q.to_csv(csvs[0],index=False)
    selected=[]
    comparisons=(("fast_persist_seed_signed","fast_fixed"),("fast_persist_seed_signed","fast_persist_seed_motion"),
                 ("slow_first_seed_signed","slow_fixed"),("slow_first_seed_signed","slow_first_seed_motion"),
                 ("slow_fixed","fast_fixed"),("slow_first_seed_signed","fast_persist_seed_signed"))
    for scope,g in q.groupby("scope"):
        p=g.groupby(["group","file","arm"]).mse.mean().unstack("arm")
        for a,b in comparisons:
            selected.append(dict(domain=scope,arm=a,reference=b,**boot(p[[a,b]],gain)))
    result=pd.DataFrame(selected)
    result.to_csv(csvs[1],index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),protocol=sha_file(ROOT/"CLOCK_DIAGNOSTIC_PROTOCOL.md"),
          data=data,exact_common_target=True,new_native_denoises=0,new_confirmation_opened=0,
          products={a.name:sha_file(a) for a in csvs}))
    print(result[["domain","arm","reference","effect_pct","file_lo","file_hi","reynolds_lo","reynolds_hi"]]
          .round(5).to_string(index=False))


if __name__=="__main__":
    run()
