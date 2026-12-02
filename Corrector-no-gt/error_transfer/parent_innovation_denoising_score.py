"""Pair legal and measured state interventions at a common autonomous history."""
import argparse

import numpy as np
import pandas as pd
import torch

from flow import sha
from .data import ROOT
from .parent_innovation_denoising import ARMS, SEEDS, TAG, Data, Readout, checkpoint, features
from .simple_res_dynamics import SCALE

R = ROOT / "results"


def paired_indices(rows):
    partner = np.empty(len(rows), dtype=np.int64)
    for _, sample in rows.groupby(["file", "condition", "t"]):
        indices = sample.sort_values("origin").index.to_numpy()
        assert len(indices)>1
        partner[indices] = np.roll(indices, 1)
    assert np.all(rows.origin.to_numpy()[partner] != rows.origin.to_numpy())
    return torch.as_tensor(partner, device="cuda")


@torch.inference_mode()
def score(model, data, arm):
    estimates, target, dots, energies = [], [], [], []
    for ids in torch.arange(len(data.rows), device="cuda").split(96):
        d = data.batch(ids)
        cond, _, observed = features(d)
        y = d["target_state"]
        p = y if arm=="measured" else model.restore(cond, observed)
        estimates.append(p)
        target.append(y)
        dims = (1, 2, 3)
        dots.append((p*y).mean(dims).cpu().numpy()*SCALE**2)
        energies.append(p.square().mean(dims).cpu().numpy()*SCALE**2)
    state = torch.cat(estimates)
    y = torch.cat(target)
    partner = paired_indices(data.rows)
    values = []
    for ids in torch.arange(len(data.rows), device="cuda").split(96):
        d = data.batch(ids)
        _, here, _ = features(d)
        p = model.predict(here, state[partner[ids]])
        delta = d["target"]
        sub = p-p.mean(2, keepdim=True)
        gains = ((2*p*delta-p.square()).mean((1, 2, 3, 4))*SCALE**2,
                 (2*sub*delta-sub.square()).mean((1, 2, 3, 4))*SCALE**2)
        values.append(torch.stack(gains, dim=1).cpu().numpy())
    vals = np.concatenate(values)
    return data.rows.assign(peer_field_gain=vals[:, 0], peer_wave_gain=vals[:, 1],
                            state_dot=np.concatenate(dots), state_power=np.concatenate(energies),
                            state_target=y.square().mean((1, 2, 3)).cpu().numpy()*SCALE**2)


def gain_difference(per_file, candidate, control):
    sections = []
    rng = np.random.default_rng(679)
    names = [candidate, control, "field_energy"]
    for _, d in per_file.groupby(level=0):
        x = d[names].to_numpy()
        sections.append(x[rng.integers(len(x), size=(10000, len(x)))].mean(axis=1))
    a, b, base = np.mean(sections, axis=0).T
    vals = per_file[names].groupby(level=0).mean().mean()
    return dict(delta_pct=100*(vals[candidate]-vals[control])/vals.field_energy,
                p025=np.percentile(100*(a-b)/base,2.5), p975=np.percentile(100*(a-b)/base,97.5),
                files=len(per_file), better=int((per_file[candidate]>per_file[control]).sum()))


def summarize():
    main = pd.read_csv(R/f"{TAG}_scores.csv.gz")
    frames = []
    diagnostics = []
    fields = ["state_power", "state_dot", "state_target"]
    for seed in sorted(main.seed.unique()):
        data = Data(int(seed), "dev")
        for arm in ARMS:
            path = checkpoint(int(seed), arm)
            c = torch.load(path, map_location="cpu")
            assert c["config"]["dev"] == data.digest
            model = Readout().cuda()
            model.load_state_dict(c["model"])
            model.eval()
            table = score(model, data, arm)
            sub = main.query('seed==@seed and arm==@arm and role=="dev" and action=="normal"')
            assert sub.weight_sha256.unique().tolist() == [sha(path)]
            keys = ["file", "condition", "origin", "t"]
            assert len(sub)==len(table)
            v = sub.merge(table, on=keys, validate="one_to_one")
            np.testing.assert_allclose(v.state_energy, v.state_target, rtol=2.e-6, atol=1.e-10)
            for scope, w in [("all", v), ("first_pair", v[v.t.eq(20)]), ("tail", v[v.t.ge(160)])]:
                pooled = w.groupby(["condition", "file"])[fields].mean().groupby(level=0).mean().mean()
                vnorm = np.sqrt(pooled.state_power*pooled.state_target)
                diagnostics.append(dict(seed=seed, arm=arm, scope=scope,
                                        state_cosine=pooled.state_dot/vnorm,
                                        optimal_rescale=pooled.state_dot/pooled.state_power))
            tab = pd.concat((main.query('seed==@seed and role=="dev" and arm==@arm'), v.assign(
                 field_gain=v.peer_field_gain, wave_gain=v.peer_wave_gain, action="peer")), ignore_index=True)
            frames.append(tab[keys+["seed", "arm", "action", "field_energy", "field_gain"]])
    all_predictions = pd.concat(frames)
    out = []
    for scope, table in [("all", all_predictions), ("first_pair", all_predictions[all_predictions.t.eq(20)]),
                         ("tail", all_predictions[all_predictions.t.ge(160)])]:
        for seed in [*SEEDS, "combined"]:
            selection = table if seed=="combined" else table[table.seed.eq(seed)]
            if selection.empty:
                continue
            values = selection.groupby(["condition","file","arm","action"])[["field_gain","field_energy"]].mean()
            cols = values.field_gain.unstack(["arm", "action"])
            cols.columns = [f"{a}_{b}" for a,b in cols.columns]
            cols["field_energy"] = values.field_energy.unstack(["arm","action"]).iloc[:,0]
            for arm in ARMS:
                candidate = f"{arm}_normal"
                comparisons = [f"{arm}_{a}" for a in ("zero","flip","peer")]
                if arm=="denoising":
                    comparisons.extend(["supervised_normal", "implicit_normal"])
                for control in comparisons:
                    out.append(dict(seed=seed, scope=scope, arm=arm, control=control,
                                    **gain_difference(cols, candidate, control)))
    results = pd.DataFrame(out)
    results.to_csv(R/f"{TAG}_paired.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(R/f"{TAG}_state.csv", index=False)
    print(results.query('seed=="combined" and scope=="all"').round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    summarize()
