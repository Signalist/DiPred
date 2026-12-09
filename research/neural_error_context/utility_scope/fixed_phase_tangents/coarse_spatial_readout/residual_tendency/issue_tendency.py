"""Apply a fitted physical tendency head to already issued numerical fields."""

import argparse
from pathlib import Path

import torch

from differential_data import Support
from fit_dynamic import setup
from stage_refinement_fields import filestamp

from field_data import target_free
from run_tendency import IntegratedTendency, MeanTendency


@torch.no_grad()
def issued(packet,weights,mode):
    assert set(packet)=={"observed","native","history","anchor","rate"}
    x,n,h,b,r=(packet[k].cuda() for k in ("observed","native","history","anchor","rate"))
    assert len(r)==len(x) and set(r.tolist())<={1,2}
    data=target_free(x,n,h,b,h,r,Support())
    model=(MeanTendency if mode=="mean" else IntegratedTendency)().cuda()
    model.load_state_dict(weights)
    d,_=model(data["query"]["empty_recurrent"],data["scale"],True)
    return (b+d).cpu(),d.cpu()


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("packet",type=Path)
    a.add_argument("weights",type=Path)
    a.add_argument("output",type=Path)
    a.add_argument("--mode",choices=("mean","integrated"),default="mean")
    a.add_argument("--input-sha")
    r=a.parse_args()
    setup()
    torch.set_num_threads(4)
    if r.input_sha:
        assert r.input_sha==filestamp(r.packet)
    data=torch.load(r.packet,map_location="cpu",weights_only=True)
    weights=torch.load(r.weights,map_location="cpu",weights_only=True)
    p,d=issued(data,weights,r.mode)
    torch.save(dict(point=p,increment=d,reference_input=filestamp(r.packet),
                    weights=filestamp(r.weights),extra_native_denoises=0),r.output)


if __name__=="__main__":
    main()
