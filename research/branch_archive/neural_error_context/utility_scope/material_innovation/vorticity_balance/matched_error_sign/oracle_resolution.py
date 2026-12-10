"""Exact four-lead and one-lead projections after the same window centering."""
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from condition_issue import RECEIPT, load_tangents
from dynamic_action import directions
from lead_resolution import ROOT, correction
from load_signal import measured_fold, source_provenance
from native_opportunity import center, tiles
from ridge_data import FOLDS, fold_arrays
from sampling_context.score_context import boot, gain
from scale_screen import binding
from score_external import GZIP
from train_prefix import configure

OUT = ROOT / "oracle"


def solution(gram, right, group):
    joint = group.T @ gram @ group
    dot = group.T @ right
    coeff = group @ (torch.linalg.pinv(joint, hermitian=True, rcond=1e-8) @ dot)
    assert (group.T @ (gram @ coeff - right)).abs().max() < 1e-9
    return coeff.squeeze(-1).transpose(1, 2).unflatten(2, (4, 8)).unsqueeze(1)


@torch.no_grad()
def project(direction, actual):
    field = direction.double()
    d = tiles(field).transpose(1, 2)
    e = tiles(center(actual)).transpose(1, 2)
    dgram = d @ d.transpose(-1, -2)
    gram = torch.diag_embed(dgram.diagonal(dim1=-2, dim2=-1)) - dgram / field.shape[2]
    right = (d * e).sum(-1, keepdim=True)
    identity = torch.eye(20, device=field.device, dtype=field.dtype)
    indicators = identity.reshape(20, 5, 4).sum(-1)
    all_coefficient = solution(gram, right, identity)
    grouped = solution(gram, right, indicators)
    # Apply precisely the same physical operator for both nested subspaces.
    return correction(field, all_coefficient), correction(field, grouped)


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    blob, y, previous = binding()
    archived = load_tangents()
    assert blob["rows"] == archived["rows"]
    records = []
    for i, group in enumerate(FOLDS):
        _, index = fold_arrays(blob["rows"], group)
        p = measured_fold(blob, y, previous, i, 42, True, "held")
        all_d = directions(p, {k: v[index].cuda() for k, v in archived["fields"].items()})
        e = p.target.double() - p.anchor.double()
        base = e.square().mean((1, 3, 4))
        for arm in ("aligned", "point_change", "zero_native"):
            field = all_d[arm]
            one, four = project(field, e)
            variants = [base, (e - one).square().mean((1, 3, 4)), (e - four).square().mean((1, 3, 4))]
            assert (variants[1].mean(1) <= variants[2].mean(1) + 1e-12).all()
            assert (variants[2].mean(1) <= base.mean(1) + 1e-12).all()
            stats = torch.stack((*variants, one.square().mean((1, 3, 4)), four.square().mean((1, 3, 4))), dim=2)
            for row, measurements in zip(p.rows, stats.cpu().tolist()):
                attrs = {k: row[k] for k in ("file", "group", "origin", "rate")}
                for lead, (original, exact_lead, exact_block, lead_power, block_power) in enumerate(measurements, 1):
                    records.append(dict(lead=lead, arm=arm, **attrs, base=original, exact_lead=exact_lead,
                                        exact_block=exact_block, lead_power=lead_power, block_power=block_power))
    frame = pd.DataFrame(records)
    assert len(frame) == 64 * 20 * 3 and not frame.duplicated(["file","origin","rate","lead","arm"]).any()
    frame.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    result = []
    for rate, p in ((0, frame), *frame.groupby("rate")):
        for arm, q in p.groupby("arm"):
            f = q.groupby(["file", "group"])[["base", "exact_lead", "exact_block"]].mean()
            for action, reference in (("exact_lead", "base"), ("exact_block", "base"), ("exact_lead", "exact_block")):
                result.append(dict(rate=rate, arm=arm, action=action, reference=reference, **boot(f[[action, reference]], gain)))
    effects = pd.DataFrame(result)
    effects.to_csv(OUT / "paired.csv", index=False)
    write(OUT / "receipt.json", dict(code=sha_file(__file__), tangent=sha_file(RECEIPT), history=source_provenance(),
          method="centered, unrestricted, exact nested least squares", used_future=True, rows=len(frame), new_denoises=0,
          products={p.name: sha_file(p) for p in OUT.glob("*.csv*")}))
    print(effects.query("rate==0").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
