"""Replay the standalone entry point on genuine held windows and time the extra head."""

from fit_driven import evaluation_inputs

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from boundary_edges import Fold
from data_band import MatchedWindows
from fit_aux_pair import ROOT
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_pairs import AUX, auxiliary
from fit_prefix_adaptation import OUT as FIT, PrefixCorrection, inputs, predict
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import RECORD, HiddenArchive
from physical_fields import SCOPES
from predict_prefix import run as standalone
from train_prefix import configure

OUT = ROOT/"prefix_inference"
WARMUP = 16
REPETITIONS = 80


@torch.inference_mode()
def replay():
    out = OUT
    out.mkdir(exist_ok=True)
    packed = [verify(p) for p in (COVERAGE,BASIS,EXPERTS,AUX)]
    cache,bank = HiddenArchive(),MatchedWindows()
    fixed,references = reference_receipts()
    _,_,_,panels = batches(Fold(0,bank.fold(0)),cache,0,*packed[:3])
    strong = FrozenReference(0,fixed)
    aux = auxiliary(0,packed[3])["forward"]
    combo = weights()
    home = FIT/"42"/"0"/"issued_context"
    checkpoint = home/"step240.pt"
    assert sha_file(checkpoint)==verify(home)["products"][checkpoint.name]
    net = PrefixCorrection().cuda().eval()
    net.load_state_dict(torch.load(checkpoint,weights_only=True,map_location="cpu"))
    results,times = [],[]
    with TemporaryDirectory() as temp:
        source = Path(temp)/"issued.npz"
        target = Path(temp)/"prediction.npy"
        for panel,item,expert in panels:
            if panel.scope not in SCOPES:
                continue
            base = expert if panel.scope==SCOPES[0] else strong.replay(item)[1]
            package,_,meta = evaluation_inputs(panel,item,0,base,combo,cache,aux)
            for rate,part in meta.groupby("rate"):
                i = part.index[0]
                x = panel.data["x"][i:i+1]
                point = package.anchor[i:i+1]
                stride = x.new_tensor([rate])
                expected = predict(net,inputs(x,point,stride)["issued_context"],point)
                np.savez(source,history=x.cpu().numpy(),frozen_blend=point.cpu().numpy(),rate=[rate])
                standalone(source,checkpoint,target,"cuda","issued_context")
                actual = np.load(target,allow_pickle=False)
                error = np.abs(actual-expected.cpu().numpy())
                assert error.max()==0
                samples = []
                for repeat in range(WARMUP+REPETITIONS):
                    torch.cuda.synchronize()
                    start = perf_counter()
                    predict(net,inputs(x,point,stride)["issued_context"],point)
                    torch.cuda.synchronize()
                    if repeat>=WARMUP:
                        samples.append(1000*(perf_counter()-start))
                key = dict(scope=panel.scope,rate=rate,file=meta.loc[i,"file"],fold=0,checkpoint=240)
                results.append(dict(**key,max_error=float(error.max()),median_ms=np.median(samples),
                                    p90_ms=np.quantile(samples,.90),samples=len(samples)))
                times.extend(dict(**key,repeat=n,ms=v) for n,v in enumerate(samples))
    report = pd.DataFrame(results)
    assert len(report)==4
    report.to_csv(out/"inference.csv",index=False)
    pd.DataFrame(times).to_csv(out/"latency.csv",index=False)
    save_receipt(out,"receipt.json",code={p:sha_file(ROOT/p) for p in ("verify_prefix_inference.py","predict_prefix.py")},
                 device=torch.cuda.get_device_name(),dtype="float32",native_cache=sha_file(RECORD/"receipt.json"),
                 frozen=references,weights=sha_file(checkpoint),timed_scope="resident input packing and correction only",
                 new_native_denoises=0,new_confirmation_opened=0)
    print(report.round(4).to_string(index=False))


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    replay()
