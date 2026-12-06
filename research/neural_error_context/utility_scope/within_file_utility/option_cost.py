"""Calculate the potential physical value of exploiting real within-file reversals."""

import json
from pathlib import Path

import pandas as pd
import torch

from fit_utility import HERE, SCREEN
from kinematics_data import device, digest
from local_data import load_pool
from rank_utility import mean_square
from readout_data import VALID
from score_directions import IDS


@torch.inference_mode()
def calculate():
    device()
    pool,meta,identity = load_pool(VALID)
    h,y = (pool[k] for k in ("h","y"))
    residual = y-h
    reference = mean_square(residual)
    scores = []
    for candidate,branch in (("native","native"),("ordinary","combo")):
        q = pool[branch]-h
        energy = mean_square(q)
        dot = (q*residual).mean((1,2,3,4))
        alone = mean_square(q-residual)
        assert (reference+energy-2*dot-alone).abs().max()<2e-8
        z = meta[IDS].assign(candidate=candidate,history=reference.cpu().numpy(),candidate_score=alone.cpu().numpy(),
                             energy=energy.cpu().numpy(),cross=dot.cpu().numpy())
        group = ["role","domain","file","rate"]
        g = z.groupby(group)
        power = g.energy.transform("mean")
        product = g.cross.transform("mean")
        beta = (z.cross/z.energy.clip(lower=1e-14)).clip(0,1)
        fixed = (product/power.clip(lower=1e-14)).clip(0,1)
        simple = g.candidate_score.transform("mean").lt(g.history.transform("mean"))
        z["oracle_file_choice"] = z.candidate_score.where(simple,z.history)
        z["oracle_start_choice"] = z[["history","candidate_score"]].min(axis=1)
        z["oracle_file_convex"] = z.history+fixed.square()*z.energy-2*fixed*z.cross
        z["oracle_start_convex"] = z.history+beta.square()*z.energy-2*beta*z.cross
        z["native_hindsight_win"] = z.candidate_score.lt(z.history)
        z["candidate_win_gain"] = (z.history-z.candidate_score).clip(lower=0)
        z["candidate_loss_size"] = (z.candidate_score-z.history).clip(lower=0)
        scores.append(z)
    actual = pd.concat(scores,ignore_index=True)
    records = pd.read_csv(SCREEN/"scores/utility_windows.csv.gz",low_memory=False)
    modes = ["activity","issue_disagreement","within_file","cross_file"]
    probes = records[records.arm.isin(modes)].pivot(index=[*IDS,"candidate"],columns="arm",values="predicted")
    together = actual.merge(probes.reset_index(),on=[*IDS,"candidate"],validate="one_to_one")
    assert len(together)==744
    for arm in modes:
        together[arm+"_choice"] = together.candidate_score.where(together[arm].gt(0),together.history)
    assert (together.oracle_start_convex-together.oracle_start_choice).max()<2e-8
    assert (together.oracle_start_convex-together.oracle_file_convex).max()<2e-8
    stem = SCREEN/"scores"
    together.to_csv(stem/"option_windows.csv.gz",index=False)
    metrics = ["history","candidate_score","oracle_file_choice","oracle_start_choice","oracle_file_convex",
               "oracle_start_convex","candidate_win_gain","candidate_loss_size",*[k+"_choice" for k in modes]]
    by = together.groupby(["role","domain","file","candidate"])[metrics].mean()
    by.to_csv(stem/"option_files.csv")
    by.groupby(level=["domain","candidate"]).mean().to_csv(stem/"option_summary.csv")
    (stem/"option_receipt.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)),window_comparisons=len(together),development=identity,
        rank_input=digest(stem/"utility_windows.csv.gz"),explicit_hindsight_only=True,new_denoises=0,
    ),indent=2)+"\n")
    print("Compared privileged file and origin bounds and realized simple selectors on all held windows.")


if __name__=="__main__":
    calculate()
