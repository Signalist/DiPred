"""Apply a fitted reader to target-free fields from one existing DiPred forecast."""

import argparse
from pathlib import Path

import torch

from differential_data import Support
from fit_dynamic import setup
from rank_model import ARMS
from rank_packets import design
from run_rank_state import predict
from stage_refinement_fields import filestamp


REQUIRED={"observed","native","history","blend","phase","intermediate","history_plane",
          "history_action","anchor","original_cap","active","rate"}


@torch.no_grad()
def prepare(packet, device="cuda"):
    assert set(packet)==REQUIRED
    p={k:v.to(device) for k,v in packet.items()}
    fields=tuple(p[k] for k in ("observed","native","history","blend","phase","intermediate"))
    shape=fields[0].shape
    assert len(shape)==5 and shape[1:3]==(2,20)
    assert all(value.shape==shape for value in (*fields,p["history_action"],p["anchor"]))
    assert p["history_plane"].shape==(shape[0],20,2*shape[-2]*shape[-1],2)
    assert p["active"].shape==p["original_cap"].shape==(shape[0],20)
    assert p["rate"].shape==(shape[0],) and set(p["rate"].tolist()) <= {1,2}
    return design(fields,p["history_plane"],p["history_action"],p["anchor"],p["original_cap"],
                  p["active"],p["rate"],Support())


def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fields",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--arm",choices=tuple(ARMS),default="signed_recurrent1")
    parser.add_argument("--weights",type=Path,nargs="+",required=True)
    parser.add_argument("--fields-sha",help="Recorded SHA256 of the target-free input bank.")
    p=parser.parse_args()
    setup()
    torch.set_num_threads(4)
    if p.fields_sha is not None:
        assert filestamp(p.fields)==p.fields_sha
    cached=torch.load(p.fields,map_location="cpu",weights_only=True)
    recipe=[torch.load(path,map_location="cpu",weights_only=True) for path in p.weights]
    point,step=predict(prepare(cached),p.arm,recipe)
    torch.save(dict(point=point,correction=step,forecast_input=filestamp(p.fields),
                    readout=[filestamp(path) for path in p.weights],extra_native_calls=0),p.output)


if __name__=="__main__":
    run()
