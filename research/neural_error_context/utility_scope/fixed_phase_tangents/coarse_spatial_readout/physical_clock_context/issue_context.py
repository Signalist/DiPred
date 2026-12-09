"""Target-free inference with the same observed-only auxiliary backtest."""

import argparse
import json
from pathlib import Path

import torch

from differential_data import Support
from fit_dynamic import setup
from stage_refinement_fields import filestamp

from clock_support import fill, prepare
from field_data import target_free
from run_context import READERS
from spatial_model import haar


@torch.no_grad()
def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fields",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--reader",choices=tuple(READERS),default="direct")
    p.add_argument("--support",choices=("signed","shifted","observed"),default="signed")
    p.add_argument("--fold-receipt",type=Path)
    p.add_argument("--field-sha")
    q=p.parse_args()
    setup()
    torch.set_num_threads(4)
    if q.field_sha:
        assert q.field_sha==filestamp(q.fields)
    pack=torch.load(q.fields,map_location="cpu",weights_only=True)
    assert set(pack)=={"observed","native","history","anchor","rate"}
    x,n,h,b,r=(pack[k].cuda() for k in ("observed","native","history","anchor","rate"))
    aux=Support()
    signed,observed=prepare(x,r,aux)
    if q.support=="signed":
        field=signed
    elif q.support=="shifted":
        field=signed.roll((x.shape[-2]//4,x.shape[-1]//2),dims=(-2,-1))
    else:
        assert q.fold_receipt is not None
        units=json.loads(q.fold_receipt.read_text())["raw_rms_multiplier"]
        assert len(units)==8
        field=observed*x.new_tensor(units).reshape(1,8,1,1,1)
    row=target_free(x,n,h,b,h,r,aux)
    f=dict(query=row["query"]["empty_recurrent"],base=b,scale=row["scale"])
    modified=fill(f,haar(field/f["scale"]))
    net=READERS[q.reader]().cuda()
    net.load_state_dict(torch.load(q.weights,map_location="cpu",weights_only=True))
    delta,_=net(modified["query"],modified["scale"],True)
    torch.save(dict(point=(b+delta).cpu(),increment=delta.cpu(),input_sha=filestamp(q.fields),
                    weight_sha=filestamp(q.weights),added_native_denoises=0),q.output)


if __name__=="__main__":
    run()
