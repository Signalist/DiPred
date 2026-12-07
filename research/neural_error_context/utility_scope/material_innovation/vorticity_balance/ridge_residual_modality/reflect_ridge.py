"""Match temporal Gram and mean of the Native increment at the new history anchor."""
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from history_ridge import OUT as HISTORY, panel
from ridge_data import FOLDS, ROOT, fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from score_external import GZIP, METRICS
from score_innovations import shared_clock
from score_ridge import measure
from train_ridge import RUNS, SEEDS, STEPS, Residual, fit_model, schedule

OUT=ROOT/"reflection"


def reflect(q):
    detail=q[:,-2:].transpose(1,2)
    field=detail.flatten(2).double()
    axis=field.mean(1,keepdim=True)
    norm=axis.norm(dim=-1,keepdim=True)
    assert (norm>0).all()
    axis=axis/norm
    parallel=(field*axis).sum(dim=-1,keepdim=True)*axis
    rev=2*parallel-field
    replay=rev.to(q).double()
    gram=(field@field.transpose(1,2))
    other=(replay@replay.transpose(1,2))
    torch.testing.assert_close(gram,other,atol=1e-5,rtol=1e-6)
    torch.testing.assert_close(field.mean(1),replay.mean(1),atol=1e-7,rtol=1e-6)
    return torch.cat([q[:,:-2],rev.reshape_as(detail).to(q).transpose(1,2)],dim=1),dict(
        max_gram_abs=(gram-other).abs().max().item(),
        max_mean_abs=(field.mean(1)-replay.mean(1)).abs().max().item(),
        orthogonal_energy=((field-parallel).square().sum((1,2))/field.square().sum((1,2))).mean().item(),
    )


def train(p):
    for seed in SEEDS:
        for fold,g in enumerate(FOLDS):
            fit,_=fold_arrays(p.rows,g)
            order=schedule(fit,seed)
            assert order==read_json(RUNS/f"schedule_{seed}_{fold}.json")
            fit_model(p,order,"history_reflect","with_native",seed,fold)
            print(seed,fold,"matched reflection",flush=True)


@torch.no_grad()
def test(p):
    extra=[]
    for seed in SEEDS:
        for fold,g in enumerate(FOLDS):
            _,held=fold_arrays(p.rows,g)
            folder=RUNS/f"history_reflect_with_native_{seed}_{fold}"
            proof=read_json(folder/"receipt.json")
            for step in STEPS:
                name=f"step{step}.pt"
                assert sha_file(folder/name)==proof["products"][name]
                m=Residual().cuda().eval()
                m.load_state_dict(torch.load(folder/name,map_location="cuda",weights_only=True))
                y=p.center[held]+m(p.features[held])
                extra+=measure(p,"history_reflection",seed,fold,"measured","measured",step,held,y)
    frame=pd.DataFrame(extra)
    old=HISTORY/"physical_leads.csv.gz"
    assert read_json(HISTORY/"receipt.json")["products"][old.name]==sha_file(old)
    joined=pd.concat([frame,pd.read_csv(old)],ignore_index=True)
    assert joined.groupby(["arm","seed","checkpoint"]).size().eq(64*20).all()
    assert not joined.duplicated(["file","origin","seed","checkpoint","arm","lead"]).any()
    joined=joined.assign(first=joined.mse.where(joined.lead.eq(1)),
                         early5=joined.mse.where(joined.lead.le(5)),late5=joined.mse.where(joined.lead.ge(16)))
    summary=[]
    for regime,data,fields in (("all_20",joined,METRICS),("same_10_targets",shared_clock(joined),("mse",))):
        for step,r in data.groupby("checkpoint"):
            for rate in (0,1,2):
                q=r if rate==0 else r[r.rate.eq(rate)]
                for seed,s in [(0,q),*q.groupby("seed")]:
                    for metric in fields:
                        table=s.groupby(["group","file","arm"])[metric].mean().unstack("arm")
                        for a,b in (("history_with_native","history_reflection"),
                                    ("history_reflection","history_without_native")):
                            summary.append(dict(regime=regime,checkpoint=step,rate=rate,seed=seed,metric=metric,
                                                arm=a,reference=b,**boot(table[[a,b]],gain)))
    return frame,pd.DataFrame(summary)


def main():
    torch.set_num_threads(4)
    p=panel()
    p.features,proof=reflect(p.features)
    train(p)
    leads, table=test(p)
    OUT.mkdir(exist_ok=True)
    leads.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    table.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(Path(__file__)),definition=sha_file(ROOT/"REFLECTION.md"),
                                 old_history=sha_file(HISTORY/"receipt.json"),inputs=proof,
                                 products={f.name:sha_file(f) for f in OUT.iterdir() if f.name!="receipt.json"}))
    print(table[(table.checkpoint==320)&(table.seed==0)&(table.rate==0)&(table.metric=="mse")][
          ["regime","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    main()
