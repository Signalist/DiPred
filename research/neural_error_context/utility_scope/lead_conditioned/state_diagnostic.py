"""Measure the effect of removing all carried states at fixed learned weights."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_leads import data, forecast
from fit_probe import targets
from kinematics_data import device, digest
from lead_data import HERE
from readout_data import VALID, frozen_state
from score_leads import model


@torch.inference_mode()
def diagnose(root):
    device()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    pack, frame, identity = data(VALID, frozen_state())
    frame = frame.drop(columns="prior")
    for scope in ("all", "cylinder_high"):
        folder = root / f"{scope}_42"
        rows = []
        weights = {}
        for arm in ("recurrent1", "recurrent4"):
            net, weights[arm] = model(folder, arm)
            for ids in np.array_split(np.arange(len(frame)), int(np.ceil(len(frame) / 24))):
                normal, en, z, _ = forecast(net, pack, ids, arm)
                reset, en_reset, rz, _ = forecast(net, pack, ids, arm, "reset")
                torch.testing.assert_close(z[:, 0], rz[:, 0], rtol=0, atol=0)
                base = pack["risk"][ids]
                physical = torch.stack((base, base + normal, base + reset, en, en_reset,
                                        (en - normal) * .5, (en_reset - reset) * .5), -1).cpu().numpy()
                assert np.isfinite(physical).all()
                for record, block in zip(frame.iloc[ids].to_dict("records"), physical):
                    for lead, (b, x, y, e, f, a, h) in enumerate(block, 1):
                        rows.append(dict(record, arm=arm, lead=lead, frozen=b, carry=x, reset=y,
                                         energy=e, reset_energy=f, alignment=a, reset_alignment=h))
        raw = pd.DataFrame(rows)
        assert len(raw) == 14880
        raw.to_csv(folder / "state_reset_leads.csv.gz", index=False)
        chosen = raw if scope == "all" else raw[targets(raw, scope)]
        shared = (chosen.rate.eq(1) & chosen.lead.mod(2).eq(0)) | (chosen.rate.eq(2) & chosen.lead.le(10))
        summary = []
        for segment, block in (("full", chosen), ("early5", chosen[chosen.lead.le(5)]),
                               ("last5", chosen[chosen.lead.ge(16)]),
                               ("shared", chosen[shared & chosen.role.eq("sim_validation")])):
            keys = ["role", "domain", "rate", "arm"]
            cols = ["frozen", "carry", "reset", "energy", "reset_energy", "alignment", "reset_alignment"]
            file = block.groupby(keys + ["file"])[cols].mean()
            table = file.groupby(level=keys).mean()
            table["files"] = file.groupby(level=keys).size()
            table["carry_vs_frozen_pct"] = 100 * (1 - table.carry / table.frozen)
            table["reset_vs_frozen_pct"] = 100 * (1 - table.reset / table.frozen)
            table["carry_vs_reset_pct"] = 100 * (1 - table.carry / table.reset)
            summary.append(table.reset_index().assign(segment=segment))
        pd.concat(summary, ignore_index=True).to_csv(folder / "state_reset.csv", index=False)
        (folder / "state_reset.json").write_text(json.dumps(dict(
            code=digest(Path(__file__)), validation=identity, weights=weights,
            native_calls=0, intervention="initial_state_reset_at_every_lead",
        ), indent=2) + "\n")
        print(root.name, scope, len(raw), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "screen")
    diagnose(parser.parse_args().output)
