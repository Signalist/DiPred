"""Check real-data forward sensitivity and readout cost after the shared forecast is issued."""
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from crossfit_anchor import read_anchor
from fit_ordered import DEST, ROOT, STEPS, forecast, load_weights, locked_source
from run_innovations import read_json
from train_prefix import configure


ARMS = ("native_ordered","native_reversed","native_current")
OUT = ROOT/"forward"


def timing(model, features, pick, c):
    for _ in range(3):
        forecast(model,features,pick,c,"native_ordered")
    samples = []
    for _ in range(20):
        torch.cuda.synchronize()
        start = perf_counter()
        forecast(model,features,pick,c,"native_ordered")
        torch.cuda.synchronize()
        samples.append((perf_counter()-start)*1000)
    return samples


def main():
    configure()
    torch.set_num_threads(4)
    data, folds, _, _, _, _ = locked_source()
    anchors, a = read_anchor()
    ref = DEST/"42/receipt.json"
    record = read_json(ref)
    comparisons,times = [],[]
    for fold,(_,held,_,_) in folds.items():
        path = DEST/"42"/str(fold)/"native_ordered"
        assert sha_file(path/"receipt.json")==record["fits"][f"{fold}/native_ordered"]
        model = load_weights(path,STEPS[-1])
        exam = [("old",data["old"],held)]
        if fold==0:
            ext = data["expanded"]
            exam.append(("expanded",ext,list(range(len(ext["x"])))))
        for panel,p,ids in exam:
            c = anchors[str(fold)]["evaluation"][panel]
            legal = {k:p[k] for k in ("x","refs","support","rate")}
            result = {key:forecast(model,legal,ids,c,key) for key in ARMS}
            y = p["y"][ids].cpu()
            for j,row in enumerate(p["rows"].iloc[ids].to_dict("records")):
                d = result["native_ordered"][j]
                base_err = (c[j]+d-y[j]).square().mean().item()
                for arm in ARMS[1:]:
                    shift = result[arm][j]-d
                    new_err = (c[j]+result[arm][j]-y[j]).square().mean().item()
                    comparisons.append(dict(fold=fold,panel=panel,file=row["file"],boundary=row["boundary"],rate=row["rate"],
                                      intervention=arm,original_mse=base_err,changed_mse=new_err,
                                      change_energy=shift.square().mean().item(),correction_energy=d.square().mean().item()))
            if fold==0:
                each_rate = p["rows"].iloc[ids].reset_index(drop=True).groupby("rate")
                for rate, rows in each_rate:
                    k = rows.index[0]
                    durations = timing(model,legal,[ids[k]],c[k:k+1])
                    times.extend(dict(panel=panel,rate=rate,repeat=j,elapsed_ms=ms) for j,ms in enumerate(durations,1))
    OUT.mkdir(exist_ok=True)
    measures = pd.DataFrame(comparisons)
    measures.to_csv(OUT/"fixed_weights.csv",index=False)
    elapsed = pd.DataFrame(times)
    elapsed.to_csv(OUT/"timing.csv",index=False)
    profile = measures.groupby(["panel","file","rate","intervention"],as_index=False).mean(numeric_only=True)
    summary = profile.groupby(["panel","rate","intervention"],as_index=False).mean(numeric_only=True)
    summary = summary.assign(relative_energy=summary.change_energy/summary.correction_energy,
                             effect_pct=100*(1-summary.changed_mse/summary.original_mse))
    summary.to_csv(OUT/"summary.csv",index=False)
    timed = elapsed.groupby(["panel","rate"]).elapsed_ms.agg(["median",lambda x:float(np.quantile(x,.95))])
    print(summary.to_string(index=False),flush=True)
    print(timed.to_string(),flush=True)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),fit=sha_file(ref),anchor=a["tensor"],
          device=torch.cuda.get_device_name(),timing_scope="cached physical fields plus correction, host transfer included",
          new_native_denoises=0,updates=0,new_confirmation_opened=0,
          products={n:sha_file(OUT/n) for n in ("fixed_weights.csv","summary.csv","timing.csv")}))


if __name__=="__main__":
    main()
