"""Build the unchanged group-out-of-fold expert mixture on added observed windows."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from build_direct_oof import OUT as GROUPS
from capture_density import CACHE_RECORD, data, read_capture
from data_band import MatchedWindows
from episode_data import Support
from actual_transfer_model import Issuance
from fit_actual_predictors import input_bundle
from fit_conditioned import metadata
from fit_dictionary import BASIS, EXPERTS, packet
from fit_episode import strategy
from fit_experts import initial, restore as restore_expert
from fit_horizon_state import save_receipt, verify
from fit_initial_seed import prediction, restore as restore_seed
from fit_joint_risk import HISTORY_FITS, NATIVE_FITS
from fit_measured_scope import format_inputs
from fit_medium_transfer import Panel
from fit_nested_ensemble import freeze_experts, sources
import fit_operator
from fit_pair_state import load
from fit_residual_coordinates import coefficients
from fit_terminal import training_metadata
from hidden_cache import HiddenArchive, tensor_keys
from initial_inputs import fold as observed_fold
from initial_seed import features as first_features
from issue_history_response import PureHistory
from issue_nested_motion import OUT as MOTION
from issue_nested_seed import OUT as SEED
from issue_numeric_seed import bind
from local_context_operator import CUTS, SCALE, observed_features, pool, query_features
from medium_matching import matched_ids
from prepare_density import ISSUED, TARGET, verified
from regime_data import HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from score_components import checked
from state_model import issued
from train_prefix import configure

ROOT = Path(__file__).resolve().parent


class DensityArchive:
    def __init__(self):
        archive = read_capture()
        self.slots = {k: i for i, k in enumerate(archive["keys"])}
        self.clean, self.hidden = archive["clean"], archive["hidden"]
        self.original = HiddenArchive()

    def lookup(self, x):
        keys = tensor_keys(x)
        if all(key in self.slots for key in keys):
            selected = [self.slots[k] for k in keys]
            return self.clean[selected].to(x), self.hidden[selected].to(x)
        if all(key in self.original.index for key in keys):
            return self.original.lookup(x)
        out = []
        for key in keys:
            if key in self.slots:
                i = self.slots[key]
                out.append((self.clean[i], self.hidden[i]))
            else:
                i = self.original.index[key]
                out.append((self.original.clean[i], self.original.hidden[i]))
        return tuple(torch.stack(part).to(x) for part in zip(*out))


def check_path(path, book, key):
    assert sha_file(path / "receipt.json") == book["fits"][key]
    return path


@torch.inference_mode()
def endpoint_history(pure, x, rows):
    field = torch.empty_like(x)
    for rate, block in rows.groupby("rate"):
        for ids in np.array_split(block.index.to_numpy(), (len(block)+7)//8):
            part = x[ids].contiguous()
            field[ids] = torch.stack([model(part, int(rate)) for model in pure.path.strict]).mean(0).to(x)
    assert all(not model.source.spatial.engine.steps for model in pure.path.strict)
    return field


@torch.no_grad()
def make_lower(fold, observations, native, history, start, rows, helper, splits):
    rates = observations.new_tensor(rows.rate.to_numpy())
    e0, e1 = observed_features(observations, helper)
    q, driver = query_features(observations, start, history, native, rates)
    change = pool(torch.cat([observations[:, :, t:t+4]-observations[:, :, t-1:t+3] for t in CUTS], dim=2))/SCALE
    motion = change*(e1.square().mean(dim=2, keepdim=True).sqrt()/
                     change.square().mean(dim=2, keepdim=True).sqrt().clamp_min(1e-8))
    p = dict(c=start, refs={HISTORY: history, "native": native}, features=(e0,e1,q,driver), motion=motion)
    model_inputs = format_inputs(p, "motion")
    d = torch.full_like(start, torch.nan)
    seed = torch.full_like(start[:, :, 0], torch.nan)
    for inner in range(3):
        ids = np.flatnonzero(rows.group.map(splits).to_numpy() == inner).tolist()
        if not ids:
            continue
        key = f"{fold}/{inner}"
        path = check_path(MOTION / key, read_json(MOTION/"receipt.json"), key)
        all_d = fit_operator.predict(fit_operator.restore(path, 480), model_inputs,
                                     list(range(len(rows))), "solve_aligned").cuda()
        head = check_path(SEED / key, read_json(SEED/"receipt.json"), key)
        features = first_features(p, observations, all_d, 48200+fold)
        val = prediction(restore_seed(head, 480), tuple(x[ids] for x in features), "seed_signed").cuda()
        d[ids], seed[ids] = all_d[ids], val
    assert d.isfinite().all() and seed.isfinite().all()
    packed = bind(observations, history, native, d, None, rows, (e0,e1))
    return Panel("measured", packed, d, seed)


def joint_measured(old, ids, dense):
    take = list(ids)
    old_p, new_p = old.data, dense.data
    refs = {k: torch.cat((old_p["refs"][k][take], new_p["refs"][k])) for k in (HISTORY,"native")}
    rows = pd.concat((old_p["rows"].iloc[take], new_p["rows"]), ignore_index=True)
    info = {k: torch.cat((old_p[k][take], new_p[k])) for k in ("x", "c", "motion")}
    info.update(rows=rows, refs=refs, features=tuple(torch.cat((a[take], b))
                for a,b in zip(old_p["features"], new_p["features"])))
    return Panel("measured", info, torch.cat((old.direct[take], dense.direct)),
                 torch.cat((old.initial[take], dense.initial)))


class CoverageSource:
    def __init__(self, with_targets):
        self.windows, self.rows, self.keys = data()
        self.archive = DensityArchive()
        self.target = None
        self.splits = checked(GROUPS, "nested_groups.csv")
        if with_targets:
            assert read_json(TARGET)["issue"] == sha_file(ISSUED)
            label = verified(TARGET, "targets")
            assert label["rows"] == self.windows["rows"] and len(label["y"]) == len(self.rows)
            self.target = label["y"].cuda()

    @torch.no_grad()
    def added(self, bank, fold):
        training, roster = training_metadata(bank, fold)
        a, _, held, matches, _, cutoff, *_ = bank.fold(fold)
        index = matched_ids(matches, len(a.data["rows"]))["measured"]
        sparse_meta = metadata(a, index, "measured")
        original_files = set(sparse_meta.file)&set(self.rows.file)
        active = self.rows.file.isin(original_files)
        indices = np.flatnonzero(active.to_numpy())
        dense_rows = self.rows.iloc[indices].reset_index(drop=True)
        assert len(original_files) >= 7 and set(dense_rows.file) == original_files
        assert set(dense_rows.group).isdisjoint(FOLDS[fold])
        assert set(dense_rows.file).isdisjoint(held[0].data["rows"].file)
        assert set(self.keys[i] for i in indices).isdisjoint(tensor_keys(training))
        entries = self.windows["anchors"][str(fold)]
        by_index = {n:j for j,n in enumerate(entries["indices"])}
        center = entries["fields"][[by_index[i] for i in indices], 0].cuda()
        x, b = (self.windows[k][indices].cuda() for k in ("x","native"))
        proxy = PureHistory(fold)
        h = endpoint_history(proxy, x, dense_rows)
        groups = self.splits[self.splits.fold.eq(fold)].set_index("group").inner
        assert dense_rows.group.map(groups).notna().all()
        helper = Support()
        panel = make_lower(fold, x, b, h, center, dense_rows, helper, groups)
        previous, _, middle, _, _ = bank.measured
        original = observed_fold(previous, FOLDS[fold], middle, fold)[2]
        probe = [int(s[0]) for _,s in a.data["rows"].iloc[index].groupby(["group","rate"]).groups.items()]
        old_x = a.data["x"][probe]
        old_rows = a.data["rows"].iloc[probe].reset_index(drop=True)
        old_refs = a.data["refs"]
        history_delta = endpoint_history(proxy, old_x, old_rows)-old_refs[HISTORY][probe]
        history_rms = float(history_delta.square().mean((1,2,3,4)).sqrt().max())
        assert history_rms < 5e-5 and history_delta.abs().max() < 2e-4, history_rms
        replay = make_lower(fold, old_x, old_refs["native"][probe], old_refs[HISTORY][probe],
                            original["c"][probe].cuda(), old_rows, helper, groups)
        replay_error = [float((replay.direct-a.direct[probe]).abs().max()),
                        float((replay.initial-a.initial[probe]).abs().max())]
        torch.testing.assert_close(replay.direct, a.direct[probe], rtol=3e-5, atol=2e-5)
        torch.testing.assert_close(replay.initial, a.initial[probe], rtol=3e-5, atol=2e-5)
        print(f"fold {fold} history RMS {history_rms:.3g}; nested direct and initial parity {replay_error}", flush=True)
        joined = joint_measured(a, index, panel)
        head, scale, _, _ = sources(42, fold, "measured")
        _, auxiliary = strategy("measured", fold, 42, cutoff)

        def base(part, ids):
            selected = None if isinstance(ids, slice) else ids
            pieces = freeze_experts(part, self.archive, [(head, scale)], selected)
            return part.base()[ids]+pieces[:,0]+pieces[:,1]

        state = [load(path/str(fold)/"pair_mse", 960) for path in (NATIVE_FITS, HISTORY_FITS)]
        data_ = input_bundle(joined, slice(None), self.archive, base, auxiliary, state, coefficients(fold), fold)
        # The source_point/source_history nesting divides by unique original groups.
        from crossfit_native_coefficients import divided
        assert divided(sparse_meta) == divided(joined.data["rows"])
        split_at = len(sparse_meta)
        new = Issuance(**{k: v[split_at:] for k,v in vars(data_).items()})
        old = Issuance(**{k: v[:split_at] for k,v in vars(data_).items()})
        proof = verify(BASIS)
        standard = BASIS/f"stats_{fold}.json"
        assert sha_file(standard) == proof["products"][standard.name]
        standard = read_json(standard)
        scalars = tuple(x.new_tensor(standard[k]) for k in ("center","scale"))
        receipt = verify(EXPERTS)
        location = check_path(EXPERTS/str(fold)/"expert_aligned", receipt, f"{fold}/expert_aligned")
        expert = restore_expert(location, 480, initial(fold))
        result, point = packet(new, scalars, metadata(panel,slice(None),"measured"), expert, audit=True)
        _, sparse = packet(old, scalars, sparse_meta, expert)
        torch.testing.assert_close(issued(result, torch.arange(len(x),device=x.device)), point, rtol=1e-5, atol=2e-6)
        return result, point, x, metadata(panel, slice(None), "measured"), indices, roster, sparse


def run():
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    bank = MatchedWindows()
    dense = CoverageSource(with_targets=False)
    out = ROOT/"anchors"
    out.mkdir(exist_ok=True)
    manifests = []
    for fold in range(len(FOLDS)):
        pack, point, _, rows, idx, _, _ = dense.added(bank, fold)
        statistics = point.square().mean((1,2,3,4)).sqrt().cpu().numpy()
        manifests.append(rows.assign(fold=fold, registration_index=idx, input_sha256=[dense.keys[i] for i in idx],
                                     anchor_rms=statistics, anchor_sha256=tensor_keys(point)))
        print(f"Fold {fold} recovered the unchanged expert mixture for {len(point)} added source windows", flush=True)
    pd.concat(manifests, ignore_index=True).to_csv(out/"anchor_manifest.csv", index=False)
    save_receipt(out, "receipt.json", code=sha_file(Path(__file__)), density=sha_file(ISSUED),
                 stages=sha_file(CACHE_RECORD/"receipt.json"), data=bank.provenance, added_targets_read=0,
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    run()
