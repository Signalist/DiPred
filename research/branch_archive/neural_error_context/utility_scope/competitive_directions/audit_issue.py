"""Refire both signed readouts on real observed windows, comparing to registered bytes."""
import pandas as pd
import torch

from direction_data import physical
from issue_readout import CompetitiveIssue
from kinematics_data import device, prepare
from readout_data import CENTERS,batches,frozen_state
from score_directions import HERE


@torch.inference_mode()
def run():
    device()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    raw = prepare("sim_validation")
    rec,y,scale,feat = next(batches("sim_validation",frozen_state()))
    assert rec[:8] == raw["meta"][:8]
    sample = raw["x"][:8].cuda().contiguous()
    scores = []
    for center in CENTERS:
        model = CompetitiveIssue(HERE/"fit_all"/f"{center}_aligned_42_1200.pt")
        actual = model(sample)
        h,u,d,info = feat[center]
        h,u,info,a = (v[:8] for v in (h,u,info,scale))
        q = model.model(info,a[:,0,...,0])[:,None,:,:,None,:]
        expected = physical(h+(q*torch.stack((u,d["aligned"][:8]),-1)).sum(-1))
        maxdiff = float((actual-expected).abs().max())
        y1 = physical(y[:8])
        frac = abs((actual-y1).square().mean().item()/(expected-y1).square().mean().item()-1)
        assert model.denoises == 32 and frac < .003 and maxdiff < .0008
        single = model(sample[:1])
        assert model.denoises == 4 and single.isfinite().all()
        scores.append(dict(center=center,batch_max_difference=maxdiff,relative_batch_mse_drift=frac,
                           denoises_single=model.denoises))
    pd.DataFrame(scores).to_csv(HERE/"issue_audit.csv",index=False)


if __name__ == "__main__":
    run()
