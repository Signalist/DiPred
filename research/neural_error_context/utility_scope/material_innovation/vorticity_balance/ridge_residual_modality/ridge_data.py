"""Load only the already used, verified equal-condition development archive."""
from dataclasses import dataclass
from pathlib import Path

import torch

from acquire_poitiers import sha_file, write
from issue_prospective_band import paths as simulated_paths, validate_issue as verify_simulated
from matched_modality import TARGET as REAL_TARGET, paths as measured_paths, validate as verify_measured
from register_prospective_band import fingerprints
from run_innovations import read_json

ROOT = Path(__file__).resolve().parent
SIM_TARGET = ROOT.parent / "prospective_full_band" / "target.json"
FOLDS = ((1781, 9000), (3562, 8062), (4406, 6281))
DOMAINS = ("measured", "numerical")
REFS = ("ordinary_ridge", "ordinary_logit", "strong_state_history", "native",
        "simple_refit", "strong_direct", "prior_final", "fforma6", "empirical", "persistence")
SCALE = 0.1


@dataclass
class Panel:
    rows: list
    features: torch.Tensor
    center: torch.Tensor
    target: torch.Tensor
    issued: dict

    def to(self, device):
        self.features = self.features.to(device)
        self.center = self.center.to(device)
        self.target = self.target.to(device)
        self.issued = {k: v.to(device) for k, v in self.issued.items()}
        return self


def fold_arrays(rows, groups):
    held = [i for i, r in enumerate(rows) if int(r["group"]) in groups]
    train = [i for i, r in enumerate(rows) if int(r["group"]) not in groups]
    assert {rows[i]["file"] for i in held}.isdisjoint({rows[i]["file"] for i in train})
    return train, held


def features(x, ridge, history, native, rates):
    """Everything before the loss is a function of the current issue and observed context."""
    end = x[:, :, -1:]
    avg = x.mean(dim=2, keepdim=True)
    trend = x[:, :, -5:].mean(dim=2, keepdim=True) - x[:, :, -10:-5].mean(dim=2, keepdim=True)
    velocity_change = torch.diff(torch.cat((end, ridge), dim=2), dim=2)
    scalar_shape = (len(x), 1, 20, 32, 64)
    lead = torch.linspace(0.05, 1, 20, device=x.device).view(1, 1, 20, 1, 1).expand(scalar_shape)
    rate = (rates-1).to(x).view(-1,1,1,1,1).expand(scalar_shape)
    context = [z.expand_as(ridge) for z in (end, avg, trend)]
    core = (*context, velocity_change, ridge-end, history-ridge)
    output = torch.cat([*(field/SCALE for field in core), lead, rate, (native-history)/SCALE], dim=1)
    assert output.shape == (len(x),16,20,32,64) and output.isfinite().all()
    return torch.nn.functional.avg_pool3d(output, (1,2,2))


def identity(row):
    return (row["file"], int(row["boundary"]), int(row["rate"]), int(row["group"]))


def verify_unique(x, y, rows):
    seen = {}
    for i, row in enumerate(rows):
        file = row["file"]
        for tag in fingerprints(x[i]) | fingerprints(y[i]):
            if tag in seen:
                assert seen[tag] == file, (seen[tag],file)
            else:
                seen[tag] = file
    return seen


def load():
    panels, names = {}, {}
    contents = []
    for domain in DOMAINS:
        real = domain == "measured"
        archive, label = measured_paths() if real else simulated_paths()
        issued = verify_measured(archive) if real else verify_simulated(archive)
        label_path = REAL_TARGET if real else SIM_TARGET
        claim = read_json(label_path)
        assert (claim.get("tensor") or claim["labels_sha256"]) == sha_file(label)
        packed = torch.load(archive,map_location="cpu",weights_only=False)
        y = torch.load(label,map_location="cpu",weights_only=True)["y"]
        ordered = sorted(range(len(y)), key=lambda i:identity(packed["rows"][i]))
        rows = [packed["rows"][i] for i in ordered]
        x, y = packed["x"][ordered], y[ordered]
        reference = {a: packed["shared"][a][ordered] for a in REFS}
        variant = packed["pred" if real else "predictions"]
        for arm in ("fit_blend","full","strict_full"):
            reference[arm] = torch.stack([p[arm][ordered] for p in variant.values()]).mean(0)
        contents.append(verify_unique(x,y,rows))
        ridge = reference["ordinary_ridge"]
        z = features(x, ridge, reference["strong_state_history"], reference["native"],
                     torch.tensor([r["rate"] for r in rows]))
        panels[domain] = Panel(rows, z, ridge, y, reference)
        names[domain] = dict(archive=sha_file(archive),target=sha_file(label),target_receipt=sha_file(label_path),
                             windows=len(y),originals=len({r["file"] for r in rows}),historic_denoises=issued["native_denoises"])
    assert len(panels["measured"].rows) == 64
    assert list(map(identity,panels["measured"].rows)) == list(map(identity,panels["numerical"].rows))
    assert not (contents[0].keys() & contents[1].keys()), "exact cross-modality frame copy"
    write(ROOT / "data_identity.json", dict(domains=names, exact_cross_file_frames=0, exact_cross_modality_frames=0,
          split=[list(g) for g in FOLDS], historical_development_only=True, new_denoises=0))
    return panels
