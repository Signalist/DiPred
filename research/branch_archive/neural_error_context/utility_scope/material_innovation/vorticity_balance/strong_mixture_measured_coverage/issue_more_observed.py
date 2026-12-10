"""Issue the original four stages once for every registered extra development input."""

from pathlib import Path

import pandas as pd
import torch

from acquire import CACHE, fingerprint, save
from acquire_poitiers import sha_file
from collect_more_observed import OUT as OBSERVED
from fit_horizon_state import save_receipt,verify
from hidden_cache import Capture,RECORD,tensor_keys
from issue_prospective_band import TIMES
from run_innovations import read_json
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"broader_issued"


@torch.inference_mode()
def run():
    receipt = verify(OBSERVED)
    assert receipt["future_targets_read"] == receipt["new_confirmation_opened"] == 0
    cache = CACHE/receipt["cache"]
    assert sha_file(cache) == receipt["tensor"]
    # The locally created archive has been bound by digest and stores time metadata.
    data = torch.load(cache,map_location="cpu",weights_only=False)
    assert set(data) == {"x","rows"} and len(data["x"]) == len(data["rows"]) == receipt["observed_windows"]
    evidence = dict(observed=sha_file(OBSERVED/"receipt.json"), stages=TIMES, single_trajectory=True,
                    native_identity=sha_file(RECORD/"receipt.json"), native_weights=read_json(
                        RECORD/"receipt.json")["identity"]["native_weight_sha256"], code=sha_file(Path(__file__)))
    if (OUT/"receipt.json").is_file():
        existing = verify(OUT)
        assert existing["design"] == evidence and existing["tensor"] == sha_file(CACHE/existing["cache"])
        return
    model = Capture()
    x = data["x"]
    products = []
    for at in range(0,len(x),8):
        b,clean,hidden = model(x[at:at+8].cuda())
        products.append((b.cpu(),clean.cpu().half(),hidden.cpu().half()))
        if at%32 == 0 or at+8 >= len(x):
            print(f"Issued {min(at+8,len(x))}/{len(x)} development windows using the original four stages",flush=True)
    b,clean,hidden = (torch.cat(k) for k in zip(*products))
    assert b.shape == x.shape and all(torch.isfinite(a).all() for a in (b,clean,hidden))
    location = CACHE/f"coverage-development-{evidence['observed'][:20]}-issued.pt"
    save(dict(x=x,native=b,clean=clean,hidden=hidden,rows=data["rows"]),location)
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(data["rows"]).assign(input_sha256=tensor_keys(x),native_sha256=[fingerprint(v) for v in b],
                                     native_denoises=4).to_csv(OUT/"issued.csv",index=False)
    save_receipt(OUT,"receipt.json",design=evidence,cache=location.name,tensor=sha_file(location),
                 observed_windows=len(x),new_native_denoises=4*len(x),future_targets_read=0,
                 new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
