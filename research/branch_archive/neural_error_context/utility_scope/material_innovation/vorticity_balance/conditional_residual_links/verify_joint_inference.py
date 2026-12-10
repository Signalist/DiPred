"""Replay the file-based correction entry on genuine held issues and time its head."""

from joint_data import ROOT, Windows

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt, verify
from fit_point_links import OUT as POINT
from hidden_cache import RECORD
from issue_correction import FIELDS, issue, loaded, prepare
from joint_corrector import predict
from train_prefix import configure

OUT = ROOT/"inference"
WARMUP = 16
TRIALS = 80
ARMS = ("aligned_recurrent","aligned_parallel")


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    bank = Windows()
    _,held,_ = bank.fold(0)
    result,samples = [],[]
    with TemporaryDirectory() as temp:
        p = Path(temp)/"packet.npz"
        q = Path(temp)/"velocity.npy"
        for item in held:
            for rate,cases in item.rows.groupby("rate"):
                slot = cases.index[0]
                all_fields = {k:getattr(item.prior,k)[slot:slot+1] if k!="clean" else item.clean[slot:slot+1]
                              for k in FIELDS}
                pack = SimpleNamespace(**all_fields)
                np.savez(p,**{key:t.cpu().numpy() for key,t in all_fields.items()})
                inquiry = prepare(pack)
                for arm in ARMS:
                    candidate = POINT/"42"/"0"/arm
                    checkpoint = candidate/"step240.pt"
                    assert verify(candidate)["products"][checkpoint.name]==sha_file(checkpoint)
                    net = loaded(checkpoint,inquiry)
                    expected = predict(net,inquiry,arm)
                    issue(p,checkpoint,q,arm,"cuda")
                    actual = np.load(q,allow_pickle=False)
                    diff = np.abs(actual-expected.cpu().numpy()).max()
                    assert diff==0
                    latency = []
                    for step in range(WARMUP+TRIALS):
                        torch.cuda.synchronize()
                        start = perf_counter()
                        predict(net,prepare(pack),arm)
                        torch.cuda.synchronize()
                        if step>=WARMUP:
                            latency.append(1000*(perf_counter()-start))
                    meta = dict(scope=item.panel.scope,rate=rate,arm=arm,file=item.rows.loc[slot,"file"])
                    result.append(dict(**meta,max_error=float(diff),median_ms=np.median(latency),
                                       p90_ms=np.quantile(latency,.9)))
                    samples.extend(dict(**meta,trial=i+1,ms=v) for i,v in enumerate(latency))
    table = pd.DataFrame(result)
    assert len(table)==8
    table.to_csv(OUT/"inference.csv",index=False)
    pd.DataFrame(samples).to_csv(OUT/"times.csv",index=False)
    save_receipt(OUT,"receipt.json",code={k:sha_file(ROOT/k) for k in ("issue_correction.py","verify_joint_inference.py")},
                 checkpoint_set=sha_file(POINT/"42"/"receipt.json"),device=torch.cuda.get_device_name(),
                 issue=sha_file(RECORD/"receipt.json"),timed_scope="device-resident feature packing and correction",
                 new_native_denoises=0,new_confirmation_opened=0)
    print(table.round(6).to_string(index=False))


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
