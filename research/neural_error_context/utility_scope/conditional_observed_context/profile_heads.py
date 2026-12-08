"""Time the incremental corrector on one issued, cached velocity window."""

from context_data import MOTION, ROOT, SIGNED, load_groups, subset

from time import perf_counter

import numpy as np
import pandas as pd
import torch

from fit_crossfit import POINT, STRICT, thaw
from fit_parity import ParityCorrector, parity_pack
from fit_phase import save, trusted
from history_basis import native_defaults
from kinematics_data import device, digest


@torch.inference_mode()
def run():
    _,[(rows,values)],fixed,_ = load_groups(with_shear=False)
    chosen = np.flatnonzero(rows.domain.eq("rayleigh_benard") & rows.panel.eq("canonical"))[:1]
    rows,fields = subset(rows,values,chosen)
    fields.pop("y")
    anchor = fixed["anchor"]
    pack = parity_pack(rows,fields,anchor)
    index = torch.tensor([0],device=pack.anchor.device)
    names = {
        "previous_aligned":(thaw(POINT/"42"/SIGNED,pack),SIGNED),
        "previous_motion":(thaw(STRICT/"42"/"trained",pack),MOTION),
    }
    parity = ParityCorrector(pack.shared.shape[1]).cuda().eval()
    folder = ROOT/"parity"/"odd_aligned"
    trusted(folder,"step480.pt")
    parity.load_state_dict(torch.load(folder/"step480.pt",map_location="cpu",weights_only=True))
    names["odd_aligned"] = (parity,"odd_aligned")
    raw = []
    for name,(model,arm) in names.items():
        for _ in range(25):
            model(pack,index,arm)
        torch.cuda.synchronize()
        for repeat in range(30):
            before = perf_counter()
            for _ in range(8):
                model(pack,index,arm)
            torch.cuda.synchronize()
            raw.append((name,repeat,(perf_counter()-before)*125,len(index),
                        sum(q.numel() for q in model.parameters())))
    out = ROOT/"profile"
    out.mkdir(exist_ok=True)
    pd.DataFrame(raw,columns=("arm","repeat","ms_per_window","batch","parameters")).to_csv(
        out/"latency.csv",index=False)
    save(out,code=digest(ROOT/"profile_heads.py"),gpu=torch.cuda.get_device_name(),
         input=rows.input_sha256.iloc[0],warmups=25,issues_per_timed_block=8,
         cached_input=True,feature_packing_included=False,new_native_denoises=0)


if __name__=="__main__":
    device()
    native_defaults()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
