"""Collect source-only strong-model histories and the last decoder feature of the same native draw."""
from pathlib import Path

import torch
import torch.nn.functional as F

from flow import CHECKPOINT, sha
from .data import CACHE, Episodes, groups
from .full_residual_matched_age import predict_without_source_donors
from .full_residual_train import atomic_save
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


SEEDS = (42, 7, 113, 971)
WINDOWS = 10


def pool(v):
    return F.avg_pool3d(v, (1,2,2), (1,2,2))


def filename(seed):
    return CACHE/f"smoother_source_s{seed}.pt"


@torch.inference_mode()
def collect():
    data = Episodes("dipred","fit")
    model = Forecast()
    draw = IssuedDraw(model.gain.path.native.native)
    model.gain.path.native = draw
    code = sha(Path(__file__))
    for seed in SEEDS:
        target = filename(seed)
        if target.is_file():
            archive = torch.load(target,map_location="cpu")
            assert archive["code"]==code and archive["backbone"]==sha(CHECKPOINT)
            del archive
            continue
        rows = []
        buffers = {k:[] for k in ("issued","raw","features","truth","mse")}
        for batch in groups(data.cases(200,"fit",seed), 4):
            seq = data.load(batch,200)
            initial = seq[:,:,:20].contiguous()
            issued, raw = [pool(initial)], [pool(initial)]
            features, mses = [], []
            ticks, decoder = [], []
            previous = initial
            def capture(module,args):
                decoder.append(args[0])
            def observe(t,h,p):
                nonlocal previous
                assert torch.equal(previous,h) and len(decoder)==4
                assert decoder[-1].shape[1:]==(48,32,64)
                assert ticks[-4:]==[99,66,33,0]
                features.append(F.avg_pool2d(decoder[-1],2))
                decoder.clear()
                raw.append(pool(draw.field))
                issued.append(pool(p))
                mses.append((seq[:,:,20+t:40+t]-p).double().square().mean((1,2,3,4)))
                previous=p
            net = draw.native.net.net
            hooks = [net.register_forward_pre_hook(lambda m,a:ticks.append(int(a[1][0]))),
                     net.out.register_forward_pre_hook(capture)]
            try:
                predict_without_source_donors(model,initial,WINDOWS,batch,observe)
                assert ticks==[99,66,33,0]*WINDOWS
            finally:
                for hook in hooks:
                    hook.remove()
            truth=pool(seq).unflatten(2,(WINDOWS+1,20)).transpose(1,2)
            vals=(torch.stack(issued,1),torch.stack(raw,1),torch.stack(features,1),truth,torch.stack(mses,1))
            for key,v in zip(buffers,vals):
                buffers[key].append(v.contiguous().cpu())
            rows.extend([dict(file=r["file"],condition=r["re"],origin=r["start"],origin_seed=seed) for r in batch])
        atomic_save(dict(code=code,backbone=sha(CHECKPOINT),rows=rows,denoising_steps=[99,66,33,0],
                         **{k:torch.cat(v) for k,v in buffers.items()}),target)
        print("source cache",seed,len(rows),flush=True)


if __name__=="__main__":
    configure("cuda")
    collect()
