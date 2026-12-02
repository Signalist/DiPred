"""Numerical controls for regional projection, travelling-wave phase, and the measured input interval."""
import json

import torch

from .data import Episodes, ROOT
from .full_residual_regional_dynamics import Design, predict
from .full_residual_spatial_response import cosine_basis
from .full_residual_strip_history import StripGrid
from .full_residual_strip_modes import Modes
from wake_audit.evaluate import configure


@torch.inference_mode()
def main():
    torch.manual_seed(409)
    grid = StripGrid().cuda()
    q = torch.randn(3, 10, 3, 56, device="cuda")
    roundtrip = float((grid.encode(grid.decode(q))-q).abs().max())
    exact_grid = StripGrid().double().cuda()
    double_roundtrip = float((exact_grid.encode(exact_grid.decode(q.double()))-q).abs().max())
    assert double_roundtrip < 2e-6
    # The native CUDA environment can force TF32 matmuls. Measure its effect on the actual centered target.
    source = Episodes("dipred","fit")
    sq_error, energy = 0., 0.
    regimes = sorted({r["re"] for r in source.rows})
    for row in source.rows:
        if row["re"] not in regimes[2::3]:
            continue
        data = torch.from_numpy(source.arrays[row["file"]]).cuda()
        for start in range(0,data.size(1)-10,23):
            field = data[None,:,start:start+10]
            original = grid.encode(field).double()
            precise = exact_grid.encode(field.double())
            diff = original-precise
            sq_error += float((diff-diff.mean(1,keepdim=True)).square().sum())
            energy += float((precise-precise.mean(1,keepdim=True)).square().sum())
    error_fraction = sq_error/energy
    assert roundtrip < .004 and error_fraction < .001
    modes = 4
    f = torch.tensor([12, 28, 44, 60], device="cuda", dtype=torch.float64)/256
    spatial = torch.linalg.qr(torch.randn(168, 2*modes, device="cuda", dtype=torch.float64)).Q.T
    def travel(t):
        phase = 2*torch.pi*t[:, None]*f
        return (phase.cos()@spatial[:modes]+phase.sin()@spatial[modes:]).reshape(len(t), 3, -1)
    ticks = torch.arange(-19, 1, device="cuda")
    past = travel(ticks)[None]
    model = Modes(travel(torch.arange(150, 950, device="cuda")))
    value = model.fit(ticks, past, [0, 1, 2])
    reversed_value = model.fit(ticks, past.flip(1), [0, 1, 2])
    future_ticks = torch.arange(71, 81, device="cuda")
    truth = travel(future_ticks)[None]
    truth = truth-truth.mean(1, keepdim=True)
    def relative(v):
        return float((model.decode(future_ticks, v)-truth).square().mean()/truth.square().mean())
    ordered, reverse = relative(value), relative(reversed_value)
    assert ordered < .02 and reverse > .5, (ordered, reverse, model.freq)
    ck = torch.load(ROOT/"weights/full_residual_regional_dynamics.pt", map_location="cuda")
    design = Design.__new__(Design)
    design.project = ck["spatial"]
    for name in ("center", "condition_axes", "condition_scale"):
        setattr(design,name,ck[name])
    design.clock = cosine_basis(20,"cuda")
    weights = {k:v.double() for k,v in ck["weights"].items()}
    x = torch.randn(3, 100, 3, 56, device="cuda",dtype=torch.float64)
    y = x.clone()
    y[:, :-20] = 5*y[:, :-20].flip(1)
    z = x.clone()
    z[:, :, (0,2)] = 5*z[:, :, (0,2)].flip(1)
    def run(seq,view):
        h,scale = design.inputs(seq)
        return predict(weights,h,scale,view)
    short = {v:float((run(x,v)-run(y,v)).abs().max()) for v in ("joint20","flow20","local20")}
    extra = float((run(x,"joint100")-run(y,"joint100")).abs().max())
    hidden = float((run(x,"local20")[:,:,:,1]-run(z,"local20")[:,:,:,1]).abs().max())
    assert max(short.values())==0 and extra>1e-5 and hidden<1e-10
    audit = dict(runtime_matmul_tf32=torch.backends.cuda.matmul.allow_tf32, coefficient_roundtrip_max=roundtrip,
                 double_roundtrip_max=double_roundtrip,measured_wave_projection_relative_mse=error_fraction,synthetic_target_frequencies=f.tolist(),
                 recovered_frequencies=model.freq.tolist(),relative_future_mse_ordered=ordered,
                 relative_future_mse_reversed=reverse,earlier_80_change_max=short,
                 earlier_80_change_joint100=extra,hidden_region_change_local20_interior=hidden)
    (ROOT/"results/full_residual_regional_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(audit)


if __name__=="__main__":
    configure("cuda")
    main()
