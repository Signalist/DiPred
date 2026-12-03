"""One physical window, lead and velocity component per row."""
import numpy as np
import pandas as pd
import torch


def rows(meta, r, d, **tags):
    mse = (d-r).square().mean((-1,-2))
    native = r.square().mean((-1,-2))
    q = d.square().mean((-1,-2))
    a = (2*r*d).mean((-1,-2))
    assert torch.allclose(mse-native,q-a,atol=3e-9,rtol=1e-4)
    frame = pd.DataFrame(torch.stack([native,q,a,mse],-1).reshape(-1,4).cpu().numpy(),
                         columns=["native","Q","A","mse"])
    for key in ("file","re","aoa","group","start"):
        frame[key] = np.repeat([m[key] for m in meta],40)
    frame["lead"] = np.tile(np.arange(1,21),2*len(meta))
    frame["channel"] = np.tile(np.repeat(["u","v"],20),len(meta))
    return frame.assign(**tags)
