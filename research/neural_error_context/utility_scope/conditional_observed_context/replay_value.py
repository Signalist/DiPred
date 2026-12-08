"""Replay the frozen forecast pair and value readout as physical velocity fields."""

from context_data import CASE, ROOT, SEEDS, context_features, load_groups

import json

import numpy as np
import pandas as pd
import torch

from fit_crossfit import final_pair
from fit_parity import REFERENCES
from fit_phase import GZIP, output_rows, save, trusted
from fit_value_reader import ARMS, OUT, legal_coefficients, restore
from history_basis import native_defaults
from kinematics_data import device, digest
from strict_motion import motion_only


@torch.inference_mode()
def point_predictions(rows,fields,anchor,seed,constant,readers):
    """The issued input fields contain no future truth."""
    assert "y" not in fields
    pack = motion_only(fields,rows,anchor)
    signed,motion = final_pair(pack,seed)
    features = pd.DataFrame(context_features(fields,anchor,signed,motion))
    reader_w = legal_coefficients(features,constant,readers)
    point = {}
    for arm,w in reader_w.items():
        weight = motion.new_tensor(w).reshape(-1,1,1,1,1)
        point[arm] = motion+weight*(signed-motion)
    return point,reader_w


@torch.inference_mode()
def run():
    identity = trusted(OUT,"window_risks.csv.gz")
    definition = json.loads((OUT/"definition.json").read_text())
    assert identity["definition"]==digest(OUT/"definition.json")
    known = pd.read_csv(OUT/"window_risks.csv.gz").query('phase=="development"')
    hold = known.set_index(["input_sha256","seed","arm"])
    assert not hold.index.has_duplicates
    _,groups,fixed,data = load_groups(with_shear=True)
    constant = definition["constant"]
    anchor = fixed["anchor"]
    final,forecast_keys = [],[]
    for rows,fields in groups:
        legal = {name:v for name,v in fields.items() if name!="y"}
        for seed in SEEDS:
            models = {arm:restore(OUT/str(seed)/arm) for arm in ARMS}
            p,w = point_predictions(rows,legal,anchor,seed,constant,models)
            for arm,point in p.items():
                idx = [(h,seed,arm) for h in rows.input_sha256]
                score = hold.loc[idx]
                actual = (point-fields["y"]).square().mean((1,2,3,4)).numpy()
                np.testing.assert_allclose(w[arm],score.coefficient,atol=3e-6,rtol=9e-5)
                np.testing.assert_allclose(actual,score.mse,atol=2e-7,rtol=4e-4)
            p.update({key:legal[key] for key in REFERENCES})
            p["frozen_point"] = legal[anchor]
            for arm,point in p.items():
                output_rows(final,rows,arm,0,seed,point,fields["y"],fields[anchor])
            forecast_keys.append(rows[CASE].assign(seed=seed))
    out = OUT/"replay"
    out.mkdir(exist_ok=True)
    pd.DataFrame(final).to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(forecast_keys,ignore_index=True).to_csv(out/"roster.csv.gz",index=False,compression=GZIP)
    save(out,data=data,fit=digest(OUT/"receipt.json"),replay_code=digest(ROOT/"replay_value.py"),
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    device()
    native_defaults()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
