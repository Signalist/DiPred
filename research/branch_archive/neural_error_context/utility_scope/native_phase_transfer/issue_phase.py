"""Run the learned signed correction on one observed twenty-frame velocity batch."""

from phase_regime_data import ROOT, descriptors

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from audit_coverage import OUT as COVERAGE
from dense_hindcast import support_error
from episode_data import Support
from fit_phase import OUT, trusted
from history_basis import XOnlyCenter, native_defaults
from kinematics_data import device, physical
from phase_corrector import PhaseHead, predict
from revision_data import ReferenceIssue


def load_head(path,pack):
    trusted(path.parent,path.name)
    model = PhaseHead(pack.shared.shape[1]).cuda().eval()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return model


def issue(x,rate,seed=42,support=None,reference=None):
    if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or not torch.isfinite(x).all():
        raise ValueError("Expected a finite N × 2 × 20 × 32 × 64 physical observation.")
    if rate not in (1,2):
        raise ValueError("Expected the issued cadence code 1 or 2.")
    ref = ReferenceIssue() if reference is None else reference
    short = Support() if support is None else support
    x = x.cuda().float().contiguous()
    chosen = trusted(COVERAGE,"source_anchor_selection.csv")["anchor"]
    start = perf_counter()
    with torch.no_grad():
        actual = ref(x)
        assert ref.denoises==len(x)*4
        q = actual["strong_state_history"]
        p = q if chosen=="strict_history" else actual[chosen]
        e = support_error(x,short)
        pack = descriptors(x,p,actual["native"],q,e,[rate]*len(x))
        path = OUT/str(seed)/"aligned"/"step480.pt"
        net = load_head(path,pack)
        field = predict(net,pack,"aligned")
    torch.cuda.synchronize()
    return field,ref.denoises,perf_counter()-start


def history_only(x,rate,seed=42):
    from dependence_check import OUT as CONTROLS

    x = x.cuda().float().contiguous()
    with torch.no_grad():
        h, *_ = XOnlyCenter()(x)
        h = physical(h)
        e = support_error(x,Support())
        pack = descriptors(x,h,h,h,e,[rate]*len(x))
        path = CONTROLS/str(seed)/"history_only"/"step480.pt"
        return predict(load_head(path,pack),pack,"aligned")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observation",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--rate",type=int,choices=(1,2),default=1)
    p.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    p.add_argument("--history-only",action="store_true")
    args = p.parse_args()
    device()
    native_defaults()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    obs = torch.from_numpy(np.load(args.observation,allow_pickle=False)).float()
    if obs.ndim==4:
        obs = obs.unsqueeze(0)
    if args.history_only:
        result = history_only(obs,args.rate,args.seed)
        print(f"{len(obs)} history-only forecasts, zero native denoises.")
    else:
        result,num,seconds = issue(obs,args.rate,args.seed)
        print(f"{len(obs)} forecasts, {num} native denoises, {seconds:.3f} s after initializing models.")
    with args.output.open("wb") as o:
        np.save(o,result.cpu().numpy(),allow_pickle=False)
