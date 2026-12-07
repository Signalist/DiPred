"""Recover the released history ensemble for interior development windows without Native."""
import inspect
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from acquire import CACHE, fingerprint, save
from acquire_poitiers import sha_file, write
from build_issue import aux_full, short_forecasts
from episode_data import Support
from issue_training_windows import ISSUED, checked_receipt, previous
from run_innovations import read_json
from strict_motion_band import OUT as STRICT_RELEASE, StrictIssue
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
RECEIPT = ROOT / "history_issue.json"
SEEDS = (42, 7, 109)


def specs():
    return dict(code=sha_file(__file__), protocol=sha_file(ROOT/"PROTOCOL.md"),
                input_receipt=sha_file(ISSUED), strict_code=sha_file(inspect.getfile(StrictIssue)),
                released_history={str(seed):sha_file(STRICT_RELEASE/str(seed)/"freeze.json") for seed in SEEDS})


def load():
    assert RECEIPT.is_file()
    receipt = read_json(RECEIPT)
    assert receipt["definition"] == specs()
    file = CACHE/receipt["file"]
    assert sha_file(file) == receipt["tensor"]
    assert receipt["calls"] == receipt["target_values_read"] == receipt["new_confirmation_opened"] == 0
    pack = torch.load(file, map_location="cpu", weights_only=False)
    xfile, _ = checked_receipt(ISSUED, "issued")
    issued = torch.load(xfile, map_location="cpu", weights_only=False)
    meta = [{k:r[k] for k in ("file","boundary","rate","x_sha256")} for r in issued["rows"]]
    assert pack["rows"] == meta
    assert pack["history_ensemble"].shape == pack["history_query"].shape == issued["x"].shape
    assert torch.equal(pack["history_query"], issued["refs"]["strict_full"])
    return pack, receipt


def replay(model, values, rate, past, auxiliary):
    h = model.source(values, rate)
    result = model.readout(values, h, rate, past, auxiliary).cpu()
    assert model.source.spatial.engine.steps == []
    assert result.shape == values.shape and result.isfinite().all()
    return result


def main():
    configure()
    torch.set_num_threads(4)
    if RECEIPT.exists():
        load()
        return
    xfile, issue = checked_receipt(ISSUED, "issued")
    pack = torch.load(xfile, map_location="cpu", weights_only=False)
    old, note = previous()
    assert issue["target_values_read"] == 0 and "y" not in pack and "y" not in old
    history = {seed: StrictIssue(seed) for seed in SEEDS}
    helper = Support()

    for rate in (1, 2):
        j = next(i for i, r in enumerate(old["rows"]) if r["rate"] == rate)
        x = old["x"][j:j+1].cuda().contiguous()
        past, aux = short_forecasts(x,helper).cuda(), aux_full(x,helper).cuda()
        for seed in SEEDS:
            observed = replay(history[seed],x,rate,past,aux)
            expected = old["predictions"][str(seed)]["strict_full"][j:j+1]
            rms = (observed-expected).square().mean().sqrt().item()
            assert rms < .0002, (seed,rate,rms)
            print("archived history RMS m/s",seed,rate,rms,flush=True)

    x = pack["x"]
    refs = {42:pack["refs"]["strict_full"]}
    refs.update({seed:torch.empty_like(x) for seed in SEEDS if seed != 42})
    rows = pd.DataFrame(pack["rows"])
    inventory = []
    for (file,rate), part in rows.groupby(["file","rate"],sort=False):
        ids = part.index.to_list()
        v = x[ids].cuda().contiguous()
        past, aux = short_forecasts(v,helper).cuda(), aux_full(v,helper).cuda()
        start = perf_counter()
        for seed in (7,109):
            refs[seed][ids] = replay(history[seed],v,int(rate),past,aux)
        if file == rows.file.iloc[0]:
            audit = replay(history[42],v,int(rate),past,aux)
            torch.testing.assert_close(audit,refs[42][ids],rtol=1e-3,atol=3e-4)
        elapsed = 1000*(perf_counter()-start)
        for j in ids:
            r = rows.loc[j]
            assert fingerprint(x[j]) == r.x_sha256
            inventory.append(dict(file=file,rate=int(rate),boundary=int(r.boundary),x_sha256=r.x_sha256,
                                  seed7_sha256=fingerprint(refs[7][j]),seed109_sha256=fingerprint(refs[109][j]),
                                  calls=0,batch_ms=elapsed))
        print(file,rate,len(ids),"pure-history windows",flush=True)

    assert len(inventory) == len(x) == 128
    records = rows[["file","boundary","rate","x_sha256"]].to_dict("records")
    output = ROOT/"history_windows.csv"
    pd.DataFrame(inventory).to_csv(output,index=False)
    spec = specs()
    path = CACHE/f"dipred-native-component-history-{spec['code'][:20]}.pt"
    save(dict(history_ensemble=torch.stack(list(refs.values())).mean(0),history_query=refs[42],rows=records),path)
    write(RECEIPT,dict(file=path.name,tensor=sha_file(path),definition=spec,older=note,
                       windows=len(records),products={output.name:sha_file(output)},calls=0,
                       target_values_read=0,new_confirmation_opened=0))


if __name__=="__main__":
    main()
