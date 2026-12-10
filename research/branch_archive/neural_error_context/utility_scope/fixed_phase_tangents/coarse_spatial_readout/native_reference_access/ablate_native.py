"""Hold the train folds fixed and separate explicit and inherited Native information."""

from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from coverage_data import make_fold, open_pools
from differential_data import Support
from field_data import fixed_space
from field_query_layout import DISAGREEMENT, NATIVE, REFERENCE, physical_bands
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from innovation_assay import long_rows, measures
from score_innovation_assay import files, shared_clock
from score_phase_tangents import boot, gain
from spatial_model import haar
from stage_refinement_fields import filestamp
import train_coverage as original


HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
BASE="frozen_spatial"
PAIRS=(("mixed_w16","inherited_native"),("mixed_w16","strict_history"),
       ("inherited_native","strict_history"),("mixed_w16",BASE),("inherited_native",BASE),
       ("strict_history","frozen_history"),("frozen_history",BASE),
       ("mixed_w16","strong_direct"),("mixed_w16","strong_state_history"),("mixed_w16","fforma6"),
       ("mixed_w16","empirical"),("mixed_w16","simple_refit"),("mixed_w16","native"))
spec=spec_from_file_location("mixed_readout_credit",HERE.parent/"first_lead_credit"/"fit_credit.py")
assert spec is not None and spec.loader is not None
core=module_from_spec(spec)
spec.loader.exec_module(core)


def hidden_native(packet, history_center=None):
    q=packet["query"].clone()
    assert q.shape[1]==82
    physical=physical_bands(q)
    physical[:,:,NATIVE].zero_()
    physical[:,:,DISAGREEMENT].zero_()
    if history_center is not None:
        physical[:,:,REFERENCE]=haar(history_center/packet["scale"]).unflatten(1,(4,2))
    assert torch.count_nonzero(q[:,48:80])==0
    for i in set(range(6))-{NATIVE,DISAGREEMENT,REFERENCE}:
        torch.testing.assert_close(physical[:,:,i],physical_bands(packet["query"])[:,:,i],atol=0,rtol=0)
    assert torch.count_nonzero(physical[:,:,NATIVE])==torch.count_nonzero(physical[:,:,DISAGREEMENT])==0
    return dict(packet,query=q,base=packet["base"] if history_center is None else history_center)


def compare(raw):
    table=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                     late5=raw.mse.where(raw.lead.ge(16)))
    rows=[]
    for step,points in table.groupby("checkpoint"):
        for name,data in [("full",points),*((f"rate{k}",q) for k,q in points.groupby("rate")),
                          *((f"matched{k}",q) for k,q in shared_clock(points).groupby("rate"))]:
            metrics=("mse",) if name.startswith("matched") else ("mse","first","early5","late5","mean_field","dynamic","lag1","lag4")
            agg=files(data,["arm"],metrics)
            for metric in metrics:
                v=agg[metric].unstack("arm")
                for a,b in PAIRS:
                    if a in v and b in v:
                        rows.append(dict(checkpoint=step,clock=name,metric=metric,arm=a,reference=b,**boot(v[[a,b]],gain)))
    return pd.DataFrame(rows)


def run():
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    helper=Support()
    prepared=open_pools(helper)
    old_meta,old,_,_,current,_=prepared
    current_history=current["references"]["frozen_history_spatial"].cuda()
    all_rows=[]
    for group in sorted(current["meta"].group.unique()):
        pools,held,ledger,meta,selection,identity=make_fold(prepared,helper,group)
        group=int(group)
        source=original.OUT/str(group)
        lock=trusted(source,"training_rows.csv")
        pd.testing.assert_frame_equal(pd.read_csv(source/"training_rows.csv"),ledger,check_dtype=False)
        slots=original.slots(ledger,original.STEPS)["mixed"]
        trusted(source,"slots_mixed.csv")
        np.testing.assert_array_equal(slots,pd.read_csv(source/"slots_mixed.csv",header=None).to_numpy())
        scale=float(original.risk(pools["current"]["target"]-pools["current"]["base"]).mean())
        assert scale==lock["fold_scale"]
        past=selection["old"]
        history_fields=old["history_endpoint"][past].cuda()
        old_refs=fixed_space(old["x"][past].cuda(),history_fields,old_meta.iloc[past].reset_index(drop=True),
                             "history_endpoint",truth=old["y"][past].cuda())
        hist_train=torch.cat((current_history[selection["current"]],old_refs))
        hist_held=current_history[selection["held"]]
        assert not torch.equal(held["base"],hist_held)
        native=current["references"]["native"][selection["held"]].cuda()
        raw_native=haar(native/held["scale"]).unflatten(1,(4,2))
        torch.testing.assert_close(physical_bands(held["query"])[:,:,NATIVE],raw_native,atol=0,rtol=0)
        stages=dict(inherited_native=(hidden_native(pools["mixed"]),hidden_native(held)),
                    strict_history=(hidden_native(pools["mixed"],hist_train),hidden_native(held,hist_held)))
        job=OUT/str(group)
        predicted={arm:core.fit(a,b,arm,slots,scale,original.STEPS,job/arm) for arm,(a,b) in stages.items()}
        y,anchor=held["target"].cpu(),held["base"].cpu()
        mask=torch.ones_like(y[:,:1])
        refs={k:v[selection["held"]] for k,v in current["references"].items() if k in
              ("native","simple_refit","linear","strong_direct","strong_state_history","fforma6","empirical","frozen_history_spatial")}
        refs["frozen_history"]=refs.pop("frozen_history_spatial")
        trusted(source,"leads.csv.gz")
        raw=pd.read_csv(source/"leads.csv.gz")
        rows=[raw[raw.arm.isin(("mixed_w16",BASE))]]
        for step in original.STEPS:
            issued={**refs,**{k:v[step] for k,v in predicted.items()}}
            for arm,p in issued.items():
                rows.append(long_rows(meta,original.SEED,"native_reference_access",arm,
                                      measures(y,p,mask,anchor,p-anchor)).assign(checkpoint=step))
        scored=pd.concat(rows,ignore_index=True)
        assert not scored.duplicated(core.KEYS+["arm"]).any()
        scored.to_csv(job/"leads.csv.gz",index=False,compression=GZIP)
        save(job,training_data=identity,previous=filestamp(source/"receipt.json"),
             methods=list(stages),seed=original.SEED,updates=len(stages)*original.STEPS[-1],
             new_native_denoises=0,new_confirmation_opened=0)
        all_rows.append(scored)
        print(group,"held attribution complete",sorted(refs),flush=True)
    joined=pd.concat(all_rows,ignore_index=True)
    joined.to_csv(OUT/"leads.csv.gz",index=False,compression=GZIP)
    pairs=compare(joined)
    pairs.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),training_code=filestamp(core.__file__),layout=filestamp(HERE/"field_query_layout.py"),protocol=filestamp(HERE/"PROTOCOL.md"),
         groups=len(all_rows),updates=2*len(all_rows)*original.STEPS[-1],new_native_denoises=0,new_confirmation_opened=0)
    print(pairs.query('checkpoint==384 and clock=="full" and metric=="mse"').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
