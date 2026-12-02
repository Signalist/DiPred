"""Pair the fixed-history contrasts for parent directions and decoder inputs."""
import argparse

import numpy as np
import pandas as pd
import torch

from flow import sha
from .parent_direction_readout import ARMS, NORMALIZED, R, RANK, STEPS, TAG, paths
from .parent_innovation_denoising_score import gain_difference

COMPARISONS = (
    ("paired_decoder_normal", "current_decoder_normal"),
    ("paired_decoder_normal", "final_fields_normal"),
    ("paired_decoder_normal", "implicit_normal"),
    ("paired_decoder_normal", "paired_decoder_zero"),
    ("paired_decoder_normal", "paired_decoder_flip"),
    ("paired_decoder_normal", "paired_decoder_wrong_parent"),
    ("measured_normal", "measured_energy_normal"),
    ("measured_normal", "measured_zero"),
    ("measured_normal", "measured_wrong_measured"),
)


def audit(rows,tag):
    for (seed,arm), table in rows.groupby(["seed","arm"]):
        p = paths(seed,arm,tag)
        assert table.weight_sha256.unique().tolist()==[sha(p)]
        ckpt = torch.load(p,map_location="cpu")
        assert ckpt["step"]==STEPS and ckpt["config"]["rank"]==RANK
        basis = ckpt["model"]["basis"]
        torch.testing.assert_close(basis.T @ basis,torch.eye(RANK), rtol=1.e-5,atol=1.e-6)
        assert len(ckpt["curve"]) == 4
        groups = table.groupby(["role","action"]).size()
        assert groups.loc["dev"].eq(216).all() and groups.loc["fit"].eq(1656).all()
    assert set(rows.arm)==set(ARMS)


def pair(rows,tag):
    dev = rows.query('role=="dev"').copy()
    result = []
    for lo,hi in ((21,40),(21,200),(161,200)):
        period = dev[(dev.t>=lo-1)&(dev.t<hi)]
        for seed in [*sorted(period.seed.unique()),"combined"]:
            d = period if seed=="combined" else period[period.seed.eq(seed)]
            fields = ["field_energy","field_gain","wave_energy","wave_gain"]
            means = d.groupby(["condition","file","arm","action"])[fields].mean()
            energies = means[["field_energy","wave_energy"]].unstack(["arm","action"])
            for metric in ("field","wave"):
                refs = energies[f"{metric}_energy"].to_numpy()
                np.testing.assert_allclose(refs, np.broadcast_to(refs[:,:1],refs.shape))
                values = means[f"{metric}_gain"].unstack(["arm","action"])
                values.columns = [f"{a}_{b}" for a,b in values.columns]
                values["field_energy"] = refs[:,0]
                for candidate, control in COMPARISONS:
                    result.append(dict(seed=seed,lo=lo,hi=hi,metric=metric,candidate=candidate,control=control,
                                       **gain_difference(values,candidate,control)))
    q = pd.DataFrame(result)
    q.to_csv(R/f"{tag}_paired.csv",index=False)
    print(q.query('seed=="combined" and lo==21 and hi==200').round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normalized",action="store_true")
    tag = NORMALIZED if parser.parse_args().normalized else TAG
    data = pd.read_csv(R/f"{tag}_files.csv.gz")
    audit(data,tag)
    pair(data,tag)
