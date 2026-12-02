"""Verify matched observer training, temporal-order intervention, spatial projection, and physical scores."""
import json
import numpy as np
import pandas as pd
import torch
from flow import CHECKPOINT,sha
from .data import ROOT
from .full_residual_wave_observer import CoarseGrid,WaveObserver,path
from .full_residual_wave_assimilation import weight_path,OBSERVERS


def audit():
    torch.manual_seed(196)
    field = torch.randn(3,2,20,32,64)
    grid = CoarseGrid()
    observed = grid.encode(field)
    torch.testing.assert_close(grid.encode(grid.decode(observed)), observed, rtol=4e-5,atol=4e-5)
    times = torch.arange(11,21).expand(3,-1)
    rows = []
    for seed in (42,7):
        paired = []
        for ordered in (True,False):
            p = path(seed,ordered)
            ck = torch.load(p,map_location="cpu")
            resume = torch.load(p.with_name(p.stem+"_resume.pt"),map_location="cpu")
            config = resume["config"]
            assert config["code_sha"] == sha(ROOT/"full_residual_wave_observer.py")
            assert resume["step"] == config["steps"] == 1200 and resume["optimizer"]["state"]
            assert len(config["fit_files"])==34 and len(config["held_files"])==12
            assert not set(config["fit_files"])&set(config["held_files"])
            net = WaveObserver(ordered)
            net.load_state_dict(ck["model"])
            forward = net.advance(net.initial(observed),times)
            reverse = net.advance(net.initial(observed.flip(1)),times)
            change = float((forward-reverse).abs().max())
            if ordered:
                assert change>1.e-3
            else:
                assert change<1.e-4
            assert forward.mean(1).abs().max()<2e-5
            paired.append(resume)
            rows.append(dict(seed=seed,ordered=ordered,best_step=ck["step"],parameters=sum(n.numel() for n in net.parameters()),
                             reversal_max_difference=change,weight_sha256=sha(p)))
        assert paired[0]["numpy_rng"]==paired[1]["numpy_rng"]
        assert torch.equal(paired[0]["torch_rng"], paired[1]["torch_rng"])
        assert paired[0]["config"]["fit_files"]==paired[1]["config"]["fit_files"]
        for observer in OBSERVERS:
            assets=np.load(weight_path(seed,observer))
            features=1 if observer=="issued" else 3
            assert assets["parent"].shape==assets["child"].shape==(3,4,features) and assets["scale"].shape==(3,2,2)
            results=pd.read_csv(ROOT/"results"/f"full_residual_wave_assimilation_{observer}_{seed}_closed.csv.gz")
            assert not results.duplicated(["arm","file","origin","t"]).any()
            assert results.groupby("arm").size().eq(24*20).all() and np.isfinite(results.mse).all()
    out = dict(checkpoint_sha=sha(CHECKPOINT), coarse_coefficients=grid.n_coeff, fits=rows,
               training_samples_each=1200*96, maintenance_source_origins_each=184,
               neural_training_extra_denoiser_calls=0, rollout_physical_horizon=400,
               measured_prefix_frames=20, latent_dimensions=96,
               fit_and_calibrate_steps="per fit: 184 source and 24 dev strong H200 trajectories; 9 derivative evaluations per trajectory per observer; 3 autonomous H400 variants per observer on 24 dev episodes",
               code_sha256={name:sha(ROOT/name) for name in ("full_residual_wave_observer.py","full_residual_wave_assimilation.py")})
    (ROOT/"results/full_residual_wave_observer_audit.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    audit()
