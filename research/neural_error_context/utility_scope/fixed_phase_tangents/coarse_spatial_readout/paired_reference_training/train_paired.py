"""Train a matched mixed reader on paired legal reference fields."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from coverage_data import make_fold, open_pools, profiles
from differential_data import Support
from field_data import development
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from innovation_assay import long_rows, measures
from score_innovation_assay import files, shared_clock
from score_phase_tangents import boot, gain
from spatial_model import SpatialCorrector
from stage_refinement_fields import filestamp
import train_coverage as control


HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
KEYS = ["file", "group", "rate", "origin", "boundary", "checkpoint", "lead"]


def issue(model, held):
    with torch.no_grad():
        prediction, _, _ = control.forward(model, held, slice(None))
    return prediction.cpu()


def compare(raw):
    log = raw.assign(first=raw.mse.where(raw.lead.eq(1)), early5=raw.mse.where(raw.lead.le(5)),
                     late5=raw.mse.where(raw.lead.ge(16)))
    pairs = []
    for (point, step), data in log.groupby(["point", "checkpoint"]):
        scopes = [("full", data), *((f"rate{r}", g) for r, g in data.groupby("rate")),
                  *((f"matched{r}", g) for r, g in shared_clock(data).groupby("rate"))]
        for clock, q in scopes:
            names = ("mse",) if clock.startswith("matched") else ("mse","first","early5","late5","dynamic","lag1","lag4")
            meters = files(q, ["arm"], names)
            for name in names:
                vals = meters[name].unstack("arm")
                for arm, ref in (("paired", "original"), ("paired", "frozen"), ("original", "frozen")):
                    pairs.append(dict(point=point, checkpoint=step, clock=clock, metric=name, arm=arm, reference=ref,
                                      **boot(vals[[arm, ref]], gain)))
    return pd.DataFrame(pairs)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    helper = Support()
    prep = open_pools(helper)
    centre = dict(development(helper))
    strong, weak = centre["strong"], centre["midpoint"]
    assert strong["meta"].equals(weak["meta"]) and torch.equal(strong["truth"], weak["truth"])
    torch.testing.assert_close(strong["center"], prep[4]["center"], atol=0, rtol=0)
    model = SpatialCorrector(width=16).cuda()
    all_rows = []
    for group in sorted(strong["meta"].group.unique()):
        pools, held, ledger, meta, selected, identity = make_fold(prep, helper, group)
        orig_job = control.OUT / str(int(group))
        prior = trusted(orig_job, "training_rows.csv")
        pd.testing.assert_frame_equal(pd.read_csv(orig_job/"training_rows.csv"),ledger,check_dtype=False)
        order = control.slots(ledger, control.STEPS)["mixed"]
        trusted(orig_job, "slots_mixed.csv")
        np.testing.assert_array_equal(order, pd.read_csv(orig_job/"slots_mixed.csv",header=None).to_numpy())
        scale = float(control.risk(pools["current"]["target"]-pools["current"]["base"]).mean())
        assert scale == prior["fold_scale"]
        length = len(pools["mixed"]["base"])
        extra = profiles(weak, selected["current"])
        weak_held = profiles(weak, selected["held"])
        assert torch.equal(extra["target"], pools["current"]["target"])
        extended = {k:torch.cat((pools["mixed"][k], extra[k]),dim=0) for k in extra}
        draws = order.copy()
        slot = np.random.default_rng(128405).integers(0, 2, size=len(draws))
        view = np.arange(len(draws))
        draws[view,slot] += length
        restored = draws.copy()
        restored[view,slot] -= length
        np.testing.assert_array_equal(order, restored)
        assert (draws[:,2:] < length).all() and (draws >= length).sum() == len(order)
        if args.smoke:
            control.fit(extended, held, 16, draws[:6], scale, (6,), None)
            print("Six real paired-reference gradient steps passed", int(group), flush=True)
            return
        folder = OUT / str(int(group))
        trained = control.fit(extended, held, 16, draws, scale, control.STEPS, folder/"paired")
        raw = []
        source_raw = pd.read_csv(orig_job/"leads.csv.gz")
        for step in control.STEPS:
            fixed_fit = orig_job/"mixed_w16"
            trusted(fixed_fit,f"step{step}.pt")
            model.load_state_dict(torch.load(fixed_fit/f"step{step}.pt",map_location="cpu",weights_only=True))
            original = dict(strong=issue(model,held),midpoint=issue(model,weak_held))
            model.load_state_dict(torch.load(folder/"paired"/f"step{step}.pt",map_location="cpu",weights_only=True))
            paired = dict(strong=trained[step],midpoint=issue(model,weak_held))
            for name, packet in (("strong", held), ("midpoint", weak_held)):
                ref, y = packet["base"].cpu(), packet["target"].cpu()
                for arm, pred in (("original",original[name]),("paired",paired[name]),("frozen",ref)):
                    values = measures(y,pred,torch.ones_like(y[:,:1]),ref,pred-ref)
                    raw.append(long_rows(meta,control.SEED,"paired_reference",arm,values).assign(point=name,checkpoint=step))
        scored = pd.concat(raw,ignore_index=True)
        original = scored[scored.arm.eq("original")&scored.point.eq("strong")]
        old = source_raw[source_raw.arm.eq("mixed_w16")]
        same = original.merge(old,on=KEYS,validate="one_to_one")
        assert len(same)==len(original)==len(old)
        np.testing.assert_allclose(same.mse_x,same.mse_y,atol=2e-9,rtol=5e-6)
        scored.to_csv(folder/"leads.csv.gz",index=False,compression=GZIP)
        pd.DataFrame(dict(update=view+1,weak_slot=slot,source_training_row=order[view,slot])).to_csv(folder/"weak_slots.csv",index=False)
        save(folder,source=filestamp(orig_job/"receipt.json"),data=identity,fold_scale=scale,updates=len(draws),
             new_native_denoises=0,new_confirmation_opened=0)
        all_rows.append(scored)
        print("held Reynolds group",int(group),"complete",flush=True)
    raw = pd.concat(all_rows,ignore_index=True)
    raw.to_csv(OUT/"leads.csv.gz",index=False,compression=GZIP)
    result = compare(raw)
    result.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),protocol=filestamp(HERE/"PROTOCOL.md"),folds=len(all_rows),
         updates=len(all_rows)*control.STEPS[-1],seed=control.SEED,new_native_denoises=0,new_confirmation_opened=0)
    print(result.query('clock=="full" and metric=="mse"').round(6).to_string(index=False),flush=True)


if __name__ == "__main__":
    run()
