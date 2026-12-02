"""Test whether source velocity scale transports signed space-time correlation across Re."""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from .data import Episodes, ROOT


@torch.inference_mode()
def signatures(ds):
    out = []
    for case in ds.rows:
        seq = torch.from_numpy(ds.arrays[case["file"]]).cuda()
        parts = seq.split([seq.size(1)//2, seq.size(1)-seq.size(1)//2],1)
        for side, block in enumerate(parts):
            speed = float(block.square().sum(0).mean().sqrt())
            field = block-block.mean(1,keepdim=True)
            # Same interior pixels for upstream and downstream displacements.
            view = F.avg_pool2d(field.transpose(0,1), 2).transpose(0,1).contiguous()
            base = view[:, :-12, :, 3:-3]
            norm = base.square().mean().clamp_min(1e-13)
            values = []
            for dx in (-3,-2,-1,0,1,2,3):
                shifted = view[:,:,:,3+dx:view.size(-1)-3+dx]
                values.append(torch.stack([(base*shifted[:,k:k+base.size(1)]).mean()/norm for k in range(13)]))
            out.append((case,side,speed,torch.stack(values).cpu().numpy()))
    return out


def compare(states):
    out = []
    lags = np.array([1,2,4,8])
    for case, side, speed, truth in states:
        peers = [(r, s, v) for r, j, s, v in states
                 if j != side and r["aoa"] == case["aoa"] and r["re"] != case["re"]]
        for rate in (.75, 1.25):
            matched = [(r,s,v) for r,s,v in peers if .60 < speed/s < 1.45 and
                       ((speed/s < .9) if rate < 1 else (speed/s > 1.1))]
            if not matched:
                continue
            donor, other, features = min(matched, key=lambda item:abs(np.log((speed/item[1])/rate)))
            for clock, ratio in (("fixed",1.), ("speed",speed/other)):
                source_times = ratio*lags
                prediction = np.stack([np.interp(source_times, np.arange(13), line) for line in features])
                for quantity, a, b in (("full",prediction,truth[:,lags]),
                                       ("directional",prediction[:3]-prediction[-1:-4:-1],
                                        truth[:3, lags]-truth[-1:-4:-1, lags])):
                    out.append(dict(file=case["file"],condition=case["re"],angle=case["aoa"],half=side,
                                    donor=donor["file"],donor_Re=donor["re"],rate=rate,ratio=speed/other,
                                    clock=clock,component=quantity,mse=np.square(a-b).mean()))
    return pd.DataFrame(out)


if __name__ == "__main__":
    data = Episodes("dipred","fit")
    rows = compare(signatures(data))
    rows.to_csv(ROOT/"results/full_residual_rate_law_source.csv", index=False)
    cols = ["rate","component","clock"]
    by_re = rows.groupby(cols+["condition","file"]).mse.mean().groupby(cols+["condition"]).mean()
    macro = by_re.groupby(cols).mean().unstack()
    macro["reduction_pct"] = 100*(1-macro.speed/macro.fixed)
    macro.to_csv(ROOT/"results/full_residual_rate_law_summary.csv")
    print("target files",rows.file.nunique(),"comparison pairs",len(rows)//4,flush=True)
    print(macro.to_string(),flush=True)
