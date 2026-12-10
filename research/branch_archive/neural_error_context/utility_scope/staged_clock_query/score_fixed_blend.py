"""Score fixed half blends, including the same blend before the trained continuation."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from assembled_packets import load_common
from audit_exact_originals import draws, interval
from episode_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save, trusted
from history_basis import XOnlyCenter
from kinematics_data import digest
from score_phase import pairs

from fit_coverage import BASE, DIRECT, OUT as WIDE, SEED, load_head
from fit_training_clock import ACTUAL, ORDER, OUT as CLOCK
from fit_wide_history import HIST_BASE, OUT as WIDE_HIST
from infer_clock import history_packet
from repeat_coverage import OUT as FITTED
from score_coverage import METRICS, references
from score_replication import GROUPS, SEEDS, file_metrics, final_mean

HERE=Path(__file__).resolve().parent
OUT=HERE/"fixed_blend"
BLEND="blend_clock2"
FROZEN="blend_first_scalar"
ORIGINAL="blend_original_wide"


@torch.inference_mode()
def run():
    setup()
    OUT.mkdir(exist_ok=True)
    _,_,_,_,held,opened,stamp=load_common(WIDE)
    history,aux=XOnlyCenter(),Support()
    assert history.issue.native is None
    physical=[]
    for r,b,p in (*held,*opened):
        scalar=history_packet(p.features.x.cpu(),r,history,aux).anchor.cpu()
        first=p.anchor.cpu()
        ids=torch.arange(len(r),device=p.anchor.device)
        fields={BASE:first,HIST_BASE:scalar,FROZEN:.5*(first+scalar)}
        for seed in SEEDS:
            root=WIDE if seed==SEED else FITTED/str(seed)
            actual={}
            for name,place in ((ACTUAL,root/"new_domain"),(ORDER[2],CLOCK/str(seed)/ORDER[2])):
                net=load_head(p,place,480)
                z=torch.cat([net(p,i,DIRECT)[0].cpu() for i in ids.split(12)])
                assert torch.equal(z[:,:,0],first[:,:,0])
                actual[name]=z
            endpoints={**fields,**actual,BLEND:.5*(scalar+actual[ORDER[2]]),
                       ORIGINAL:.5*(scalar+actual[ACTUAL])}
            for arm,z in endpoints.items():
                output_rows(physical,r,arm,480,seed,z,b["y"],first)
    rows=pd.DataFrame(physical)
    rows.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    record=file_metrics(rows)
    fixed=final_mean(record,SEEDS)
    published=references().assign(seed="mean_seed")
    full=pd.concat((record.assign(seed=lambda x:x.seed.astype(str)),fixed,published),ignore_index=True)
    assert not full.duplicated(GROUPS).any()
    full.to_csv(OUT/"files.csv.gz",index=False,compression=GZIP)
    full.groupby([*GROUPS[:5],"seed"])[METRICS].mean().reset_index().to_csv(OUT/"absolute.csv",index=False)
    compare(full)
    save(OUT,code=digest(Path(__file__)),protocol=digest(HERE/"COMPLEMENTARITY_PROTOCOL.md"),
         source=stamp,native_clock=digest(CLOCK/"receipt.json"),wide_history=digest(WIDE_HIST/"receipt.json"),
         fixed_weight=.5,seeds=list(SEEDS),updates=0,new_native_denoises=0,new_confirmation_opened=0)


def compare(full):
    r=np.random.default_rng(63350)
    exact,stats={},[]
    keys=[*GROUPS[:4],"seed"]
    for tag,p in full.groupby(keys):
        a={name:v.set_index("file").sort_index() for name,v in p.groupby("arm")}
        if BLEND not in a:
            continue
        for name in (BLEND,FROZEN,ORIGINAL):
            for ref in (FROZEN,ORIGINAL,BASE,HIST_BASE,ACTUAL,ORDER[2],"native","simple_refit","empirical","fforma12"):
                if name==ref or ref not in a:
                    continue
                assert a[name].index.equals(a[ref].index)
                for m in METRICS[:-1]:
                    v=pairs(a[name],a[ref],m,r)
                    if not v:
                        continue
                    if tag[-1]=="mean_seed" and tag[3]=="pooled" and 3<=len(a[name])<=10:
                        n=len(a[name])
                        if n not in exact:
                            exact[n]=draws(n)
                        v["group_lo"],v["group_hi"]=interval(a[name][m].to_numpy(),a[ref][m].to_numpy(),*exact[n])
                    stats.append(dict(zip(keys,tag),arm=name,reference=ref,metric=m,**v))
    report=pd.DataFrame(stats)
    report.to_csv(OUT/"paired.csv",index=False)
    print(report.query('seed=="mean_seed" and rate=="pooled" and arm==@BLEND and metric in ["mse","lag1"] and reference in [@FROZEN,@HIST_BASE]')[
          ["domain","panel","reference","metric","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    run()
