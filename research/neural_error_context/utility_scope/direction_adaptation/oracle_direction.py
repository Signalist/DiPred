"""Truth-informed direction probes on previous source tests and opened development facilities."""
import json
from pathlib import Path

import pandas as pd
import torch

from episode_data import HERE, STATE, VALID, device, prepare, subsets, tiles, centered, ANCHOR, file_hash
from cadence_data import Context, AMP, SCOPE
from direction_data import features_from, by_ref
from replay_development import packets
from causal_state import ResidualState, state_inputs
from strong_center import frozen_center


def norm_on_patch(t):
    scale = t.square().mean((1, 4), keepdim=True).sqrt()
    return t / scale.clamp_min(1e-8)


def turn(t):
    v = t.unflatten(-1, (2, 64))
    return torch.stack((-v[..., 1, :], v[..., 0, :]), dim=-2).flatten(-2)


def matrix_bases(t):
    u, v = t.unflatten(-1, (2, 64)).unbind(-2)
    z = torch.zeros_like(u)
    return [torch.cat((u, z), -1), torch.cat((v, z), -1),
            torch.cat((z, u), -1), torch.cat((z, v), -1)]


def models_for(seed):
    path = STATE / "strong_replicate" / f"state_carry_{seed}_1800.pt"
    q = torch.load(path, map_location="cpu")
    model = ResidualState(q["width"], "state_carry").cuda().eval()
    model.load_state_dict(q["weight"])
    return model, path


def fit_oracle(target, directions):
    n, leads, h, w, channels = target.shape
    g = torch.stack([norm_on_patch(p) for p in directions], -1)
    g = g.permute(0, 2, 3, 1, 4, 5).reshape(n, h, w, -1, len(directions)).double()
    g2 = g.transpose(-1, -2)
    e = target.permute(0, 2, 3, 1, 4).reshape(n, h, w, -1, 1).double()
    gram = g2 @ g / (leads * channels)
    rhs = g2 @ e / (leads * channels)
    eye = torch.eye(len(directions), device=e.device, dtype=e.dtype)
    fitted = torch.linalg.solve(gram + 5e-6 * eye, rhs)
    field = (g @ fitted).reshape(n, h, w, leads, channels).permute(0, 3, 1, 2, 4)
    return field.float()


def calculate(meta, anchor, y, fields, seed):
    e = y - anchor
    statistics = []
    for name, d in fields.items():
        moved = d.roll(shifts=(1, 2), dims=(2, 3))
        other1 = d.roll(shifts=(0, 2), dims=(2, 3))
        other2 = d.roll(shifts=(-1, -2), dims=(2, 3))
        directions = dict(unchanged=None, scalar=[d], turn=[d, turn(d)], spatial_two=[d, moved],
                          matrix=matrix_bases(d), spatial_four=[d, moved, other1, other2])
        for mode, q in directions.items():
            t = d if q is None else fit_oracle(e, q)
            value = (e - t).square().mean((2, 3, 4))
            hist = e.square().mean((2, 3, 4))
            for i, row in enumerate(meta):
                info = dict(row, direction=name, probe=mode, seed=seed)
                statistics.extend(dict(info, lead=l + 1, mse=a, H=b)
                                  for l, (a, b) in enumerate(zip(value[i].tolist(), hist[i].tolist())))
    return statistics


@torch.inference_mode()
def run():
    device()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    hplus = frozen_center()
    context = Context()
    weights = [models_for(s) for s in [42, 7, 109]]
    all_rows = []
    for role in VALID:
        raw = prepare(role)
        ix = subsets(raw, role)
        p = centered(role)
        for start in range(0, len(ix), 12):
            ids = ix[start:start + 12]
            sl = slice(start, start + len(ids))
            z = {k: p[k][sl].cuda() for k in ("h", "y", "mag", "odd", "u", "unit")}
            H, y = z["h"], z["y"]
            refs = by_ref(raw["refs"][ids].cuda())
            for seed, (net, _) in zip([42, 7, 109], weights):
                d = net(*state_inputs(z, slice(None), "state_carry"))
                all_rows.extend(calculate(p["meta"][sl], H, y,
                    dict(previous_signed=d, native=tiles(refs["native"]) - H,
                         history_spectral=tiles(refs["fforma6"]) - H), seed))
        print(role, len(ix), flush=True)
    for role in ("meshgraphnets", "ntnu"):
        for raw, records in packets(role):
            x, y, b, v = [raw[k].cuda().contiguous() for k in ("x", "y", "b", "v")]
            ctx, refs = context(x, b, v)
            with torch.autocast(device_type="cuda", dtype=AMP):
                h = hplus(*[ctx[k].float() for k in ("hist", "support", "history_issue", "center", "scale")], None)
            z = features_from(x, ctx["support"].float(), refs)
            for k in ("mag", "odd", "u"):
                z[k] = z[k].half()
            H = tiles(h)
            for seed, (net, _) in zip([42, 7, 109], weights):
                d = net(*state_inputs(z, slice(None), "state_carry"))
                all_rows.extend(calculate(records, H, tiles(y),
                    dict(previous_signed=d, native=tiles(b) - H, history_spectral=tiles(refs["fforma6"]) - H), seed))
        print(role, flush=True)
    out = HERE / "oracle"
    out.mkdir(exist_ok=True)
    import pandas as pd
    f = pd.DataFrame(all_rows)
    f.to_csv(out / "leads.csv.gz", index=False)
    keys = ["role", "domain", "rate", "seed", "direction", "probe", "file"]
    files = f.groupby(keys)[["mse", "H"]].mean()
    files.to_csv(out / "files.csv")
    domains = files.groupby(level=keys[:-1]).mean()
    domains["gain_pct"] = 100 * (1 - domains.mse / domains.H)
    domains.to_csv(out / "domains.csv")
    unique = {p.name: file_hash(p) for _, p in weights}
    (out / "scope.json").write_text(json.dumps(dict(weights=unique, anchor=file_hash(ANCHOR),
        verification="truth-informed only", already_open_replays=["meshgraphnets", "ntnu"]), indent=2) + "\n")


if __name__ == "__main__":
    run()
