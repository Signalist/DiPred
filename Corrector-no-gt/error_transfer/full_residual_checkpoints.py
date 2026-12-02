"""Account for completed source optimizations and verify their paired development exports."""
import hashlib

import numpy as np
import pandas as pd
import torch

from flow import records
from .data import ROOT
from .full_residual import FullResidual


def verify():
    fit={r["file"] for r in records("train")}
    dev={r["file"] for r in records("development")}
    assert not fit&dev
    out=[]
    for p in sorted((ROOT/"weights").glob("full_residual_*_resume.pt")):
        ck=torch.load(p,map_location="cpu")
        cfg=ck["config"]
        if ck["step"]!=cfg["steps"]:
            continue
        trained=p.with_name(p.name.replace("_resume.pt",".pt"))
        best=torch.load(trained,map_location="cpu")
        assert best["config"]==cfg
        net=FullResidual(cfg["width"],cfg["interaction"],geometry=cfg["objective"] in ("warp","warpfirst"),architecture=cfg.get("architecture","local"),target=cfg["objective"])
        net.load_state_dict(best["model"])
        assert all(v.isfinite().all() for v in net.state_dict().values())
        assert ck["optimizer"]["state"] and ck["schedule"]["last_epoch"]==ck["step"]
        assert ck["cuda_rng"] and len(ck["torch_rng"]) and ck["numpy_rng"]["bit_generator"]=="PCG64"
        curve=pd.DataFrame(ck["curve"])
        bestrow=curve.loc[curve.dev_primary.idxmin()]
        assert best["step"]==bestrow.step and abs(best["dev"]["primary"]-bestrow.dev_primary)<1e-12
        rows_train=cfg["batch"]*4*sum(v["start_window"]+v["unroll"] for v in ck["progress"])
        assert rows_train==ck["backbone_sample_calls"]
        out.append(dict(checkpoint=trained.name,seed=cfg["seed"],objective=cfg["objective"],interaction=cfg["interaction"],
                        width=cfg["width"],rate_mode=cfg.get("rate_mode","none"),phase_pairs=cfg.get("phase_pairs","none"),loss_units=cfg.get("loss_units","physical"),variant=cfg.get("variant",""),steps=ck["step"],batch=cfg["batch"],
                        max_unroll=cfg["max_unroll"],selected_step=best["step"],parameters=sum(x.numel() for x in net.parameters()),
                        bytes=trained.stat().st_size,optimizer_sample_denoiser_calls=rows_train,
                        validation_sample_denoiser_calls=len(curve)*(2*len(dev)+len(fit))*10*4,
                        extra_training_label_sample_calls=ck["extra_label_calls"],training_label_cache_hits=ck["cache_hits"],
                        optimization_and_validation_seconds=ck["seconds"],dev_primary=best["dev"]["primary"],
                        deployment_sha256=hashlib.sha256(trained.read_bytes()).hexdigest()))
    pd.DataFrame(out).to_csv(ROOT/"results/full_residual_training_cost.csv",index=False)
    h=400
    for path in sorted((ROOT/"results/matched").glob(f"full_residual_dev_{h}_*.csv.gz")):
        d=pd.read_csv(path)
        assert set(d.file)==dev and set(d.origin)=={0,400} and set(d.t)==set(range(0,h,20))
        assert len(d)==len(dev)*2*(h//20) and not d.duplicated(["file","origin","t"]).any()
        assert np.isfinite(d.select_dtypes("number")).all().all()
        assert np.allclose(d[[f"e{i}" for i in range(1,21)]].mean(axis=1),d.mse,rtol=3e-6)
    print("checked completed training states",len(out),"and all available paired H400 exports",flush=True)


if __name__=="__main__":
    verify()
