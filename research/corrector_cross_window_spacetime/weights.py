"""Select common positive coefficients using development and signed existing models."""

from statistics import mean

import torch

from research.corrector_residual_feedback.model import model
from research.corrector_residual_optimization.fit import track_weights
from research.corrector_spacetime_optimization.diagnostics import probe_indices
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_transfer_diagnosis.development import keyed_table
from research.corrector_window_study.data import read_json

from .loss import BOUNDARY, TERMS, loss_values
from .matrix import HISTORY_BRANCHES
from .model import correction
from .protocol import OUT, ROOT


def load_archived(row, device):
    net = model(12, device)
    net.load_state_dict(torch.load(ROOT / row["path"], map_location=device, weights_only=True))
    return net.eval()


@torch.inference_mode()
def risk(net, data, design, scale):
    weights = track_weights(data)
    y = (data.y.double() - data.p.double())
    out = [((correction(net, x, scale).double() - target).square().mean((1, 2, 3, 4)))
           for x, target in zip(design.split(8), y.split(8))]
    return float((torch.cat(out) * weights).sum())


def vectors(net, x, y, h, weights):
    values = loss_values(net(x), y, h, weights)
    params = tuple(net.parameters())
    grads = {}
    for index, (name, value) in enumerate(values.items()):
        parts = torch.autograd.grad(value, params, retain_graph=index + 1 < len(values))
        vector = torch.cat([t.flatten() for t in parts])
        assert torch.isfinite(vector).all() and torch.isfinite(value)
        grads[name] = vector, float(value.detach())
    return grads


def select(library, expanded, design, train, train_design, history, scale):
    output = OUT / "common_weights.json"
    if output.is_file():
        return read_json(output)["weights"]
    device = expanded.p.device
    risks = {}
    evidence = []
    for branch in HISTORY_BRANCHES:
        archives = library[branch]
        baseline = load_archived(archives[()]["training"][-1], device)
        risks[branch] = risk(baseline, expanded, design[branch], scale)
        for term in TERMS:
            for weight in (.01, .1, 1.):
                record = archives[((term, weight),)]
                final = record["training"][-1]
                net = load_archived(final, device)
                actual = risk(net, expanded, design[branch], scale)
                evidence.append(dict(branch=branch, term=term, weight=weight, source=record["source"],
                                     checkpoint_sha256=final["sha256"], dev_mse=actual, dev_ratio=actual/risks[branch]))
    common = {t: min((.01, .1, 1.), key=lambda w: (mean(r["dev_ratio"] for r in evidence if r["term"] == t and r["weight"] == w), w))
              for t in TERMS}
    weights = {**common, BOUNDARY[0]: common["velocity"]/19, BOUNDARY[1]: common["acceleration"]/18}
    gradient_rows = []
    targets = (train.y-train.p)/scale
    for branch in HISTORY_BRANCHES:
        prefix = library[branch][()]["training"][6]
        prefix_net = load_archived(prefix, device)
        for batch, ids in enumerate(probe_indices(train.cases)):
            grad = vectors(prefix_net, train_design[branch][ids], targets[ids], history[ids], weights)
            mse = grad["mse"][0]
            joint = mse + sum(weight*grad[t][0] for t, weight in weights.items())
            pre = float(joint.norm())
            post = min(pre, 1.)
            for name, (g, value) in grad.items():
                norm = float(g.norm())
                coeff = weights.get(name, 1.)
                denom = float(mse.norm())
                cosine = float((mse@g)/(mse.norm()*g.norm()).clamp_min(1e-12))
                gradient_rows.append(dict(scope="main", branch=branch, step=1000, batch=batch, term=name,
                                          raw_loss=value, gradient_norm=norm, cosine_to_mse=cosine, coefficient=coeff,
                                          weighted_norm=coeff*norm, ratio_to_mse=coeff*norm/max(denom, 1e-12),
                                          clip_applied=pre>1., joint_preclip=pre, joint_postclip=post))
    keyed_table(OUT / "weight_candidates.csv", evidence)
    keyed_table(OUT / "gradient_diagnostics.csv", gradient_rows)
    atomic_json(output, dict(weights=common, baselines=risks))
    print("COMMON WEIGHTS", common, flush=True)
    return common
