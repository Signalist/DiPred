"""Separate the frozen mean gain from dynamic information after the strongest measured point."""
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from direction_probe import center, dot, norm, project, tiles, unit
from fit_signed_state import BASE, PURE, anchors
from train_prefix import configure
from utility_data import ROOT, banks

OUT = ROOT / "strong_diagnostic"


@torch.inference_mode()
def panel_details(data, name):
    r = data["refs"]
    strong = r[BASE].double()
    pure = r[PURE].double()
    difference = strong - pure
    delta_leads = center(difference).abs().max()
    assert delta_leads.item() < 5e-7
    residual = data["y"].double() - strong
    pure_residual = data["y"].double() - pure
    directions = dict(native_point=r["native"].double() - strong,
                      published_native_difference=r["full"].double() - r["strict_full"].double(),
                      history=r["strict_full"].double() - r["strong_state_history"].double())
    first = unit(tiles(center(r["strong_state_history"].double() - pure)))
    second = unit(project(tiles(center(data["x"][:, :, -1:].double() - pure)), first))
    for kind, raw in tuple(directions.items()):
        directions[kind] = project(tiles(center(raw)), first, second)
    shifted = directions["published_native_difference"]
    shifted = unit(project(shifted.roll((2, 4), (2, 3)), first, second)) * norm(shifted).unsqueeze(-1)
    directions["space_mismatch"] = shifted
    panels = []
    e = tiles(residual)
    for direction, v in directions.items():
        m = dot(e, v)
        power = dot(v, v)
        signed = (m / power.clamp_min(1e-14)).clamp(-1, 1)
        local = (e - signed.unsqueeze(-1)*v).square().mean((1,2,3,4))
        window = (m.mean((1,2,3)) / power.mean((1,2,3)).clamp_min(1e-14)).clamp(-1, 1)
        global_ = (e - v*window[:,None,None,None,None]).square().mean((1,2,3,4))
        means = (pure_residual.square().mean((1,2,3,4)), residual.square().mean((1,2,3,4)), local, global_)
        trace = torch.stack(means, dim=1).cpu().numpy()
        fields = pd.DataFrame(trace, columns=["strict", "strong", "local_oracle", "global_oracle"])
        keys = data["rows"][["file","group","boundary","rate"]].reset_index(drop=True)
        panels.append(pd.concat((keys,fields), axis=1).assign(panel=name, direction=direction))
    return pd.concat(panels, ignore_index=True), float(delta_leads.item())


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    archive, proof, _ = banks()
    binding = anchors(archive)
    results, drift = zip(*(panel_details(p, k) for k, p in archive.items()))
    raw = pd.concat(results, ignore_index=True)
    raw.to_csv(OUT / "windows.csv", index=False)
    u = raw.groupby(["panel", "file", "rate", "direction"]).mean(numeric_only=True).groupby(
        level=["panel", "rate", "direction"]).mean()
    ratios = pd.DataFrame(dict(native_mean_pct=100*(1-u.strong/u.strict),
        global_oracle_pct=100*(1-u.global_oracle/u.strong), local_oracle_pct=100*(1-u.local_oracle/u.strong)))
    out = ratios.reset_index()
    whole = ratios.groupby(level=["panel","direction"]).mean().reset_index().assign(rate=0)
    pd.concat((out, whole), ignore_index=True).to_csv(OUT / "summary.csv", index=False)
    write(OUT / "receipt.json", dict(code=sha_file(__file__), archive=proof, expanded=binding,
          native_increment_dynamic_max_m_s=max(drift), new_native_denoises=0, new_confirmation_opened=0,
          products={p.name: sha_file(p) for p in OUT.glob("*.csv")}))
    print(whole.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
