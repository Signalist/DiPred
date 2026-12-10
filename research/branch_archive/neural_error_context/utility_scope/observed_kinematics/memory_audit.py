"""Measure how much an early latent perturbation can survive the fitted material update."""
import pandas as pd
import torch
from torch.nn import functional as F

from kinematics_data import HERE, VALID, device
from material_state import backtrace, lifted, model_inputs
from run_material import dataset, nets_from


def measure(net, inputs):
    used = []
    hook = net.admission.register_forward_hook(lambda module, args, out: used.append(out.sigmoid()))
    net(*inputs)
    hook.remove()
    transport = torch.sinh(inputs[-1][..., :2])
    grid = (backtrace(transport, reverse=net.arm == "reverse_material")
            if net.arm != "eulerian" else None)
    current = torch.ones_like(lifted(used[0][:, :, 0]))
    alive = []
    for frame in used[0].unbind(2):
        if grid is not None:
            current = F.grid_sample(current, grid, padding_mode="border", align_corners=False)
        current = current * (1-lifted(frame))
        alive.append(current.mean((1,2,3)))
    return torch.stack(alive, 1), transport.norm(dim=-1).mean((1,2))


@torch.inference_mode()
def run():
    device()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    arms = ["material", "eulerian", "reverse_material"]
    rows = []
    scopes = ("material_all", "material_cylinder_high")
    loaded = {s: nets_from(HERE/s, arms, [42], 1200)[1] for s in scopes}
    for role in VALID:
        p = dataset(role)
        for i in range(0, len(p["meta"]), 16):
            sl = slice(i, i+16)
            k = ("mag", "odd", "u", "unit", "support_cross", "kinematics")
            fields = {key: p[key][sl].cuda() for key in k}
            for scope in scopes:
                for (arm, seed), net in loaded[scope].items():
                    estimate, speed = measure(net, model_inputs(fields, slice(None), arm))
                    for header, v, d in zip(p["meta"][sl], estimate.cpu().tolist(), speed.cpu().tolist()):
                        rows.append(dict(header, arm=arm, scope=scope, seed=seed, speed_pixels_per_frame=d,
                                         **{f"survives_{i}": v[i-1] for i in (1, 2, 4, 8, 12, 20)}))
    pd.DataFrame(rows).to_csv(HERE/"memory_survival.csv.gz", index=False)


if __name__ == "__main__":
    run()
