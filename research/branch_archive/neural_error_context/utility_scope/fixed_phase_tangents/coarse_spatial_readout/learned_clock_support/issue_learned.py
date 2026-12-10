"""Issue the learned auxiliary support and correction using only a forecast packet."""

import argparse
from pathlib import Path

import torch

from differential_data import Support
from fit_dynamic import setup
from stage_refinement_fields import filestamp

from auxiliary import ShortForecast, apply, signed, support_inputs
from field_data import target_free
from run_learned import options
from run_tendency import MeanTendency


@torch.no_grad()
def run():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("packet",type=Path)
    a.add_argument("auxiliary",type=Path)
    a.add_argument("reader",type=Path)
    a.add_argument("output",type=Path)
    a.add_argument("--context",choices=("learned_signed","learned_shifted"),default="learned_signed")
    a.add_argument("--field-sha")
    p=a.parse_args()
    setup()
    torch.set_num_threads(4)
    if p.field_sha:
        assert filestamp(p.packet)==p.field_sha
    case=torch.load(p.packet,map_location="cpu",weights_only=True)
    assert set(case)=={"observed","native","history","anchor","rate"}
    x,n,h,b,r=(case[k].cuda() for k in ("observed","native","history","anchor","rate"))
    q,support_target=support_inputs(x,r)
    aux=ShortForecast().cuda()
    aux.load_state_dict(torch.load(p.auxiliary,map_location="cpu",weights_only=True))
    support_pred=apply(aux,q)
    row=target_free(x,n,h,b,h,r,Support())
    model=MeanTendency().cuda()
    model.load_state_dict(torch.load(p.reader,map_location="cpu",weights_only=True))
    inputs=dict(query=row["query"]["empty_recurrent"],scale=row["scale"],base=b)
    conditioned=options(inputs,signed(support_target,support_pred))[p.context]
    delta,_=model(conditioned["query"],conditioned["scale"],True)
    torch.save(dict(point=(b+delta).cpu(),increment=delta.cpu(),observed_auxiliary=support_pred.cpu(),
                    packet=filestamp(p.packet),weights=filestamp(p.reader),auxiliary=filestamp(p.auxiliary),
                    added_native_denoises=0),p.output)


if __name__=="__main__":
    run()
