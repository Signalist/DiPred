"""Fit and score scale readouts on fixed source and Reynolds-held development files."""

import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from audit_free_increments import diagnostics
from collect_more_targets import OUT as TARGETS
from data_band import MatchedWindows
from density_model import prepare
from episode_model import UNIT
from fit_broad_coverage import ANCHOR_LABEL, load_supervision
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from fit_phase_clock import source_order
from hidden_cache import HiddenArchive, tensor_keys
from issue_base_broad import NATIVE, original_issued
from issue_direction_panel import TAG
from prepare_broad_context import OUT as CONTEXT, load_context
from ridge_data import FOLDS
from run_innovations import read_json
from scale_readout import ARMS, ScaleReadout, inputs, predict
from score_components import checked
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'readout_fits'
STEPS = (240, 480)
REFERENCES = ('native', 'simple_refit', 'strong_direct', 'strong_state_history', 'ordinary_ridge', 'empirical')


def mismatch(rows):
    mapping = np.empty(len(rows), dtype=np.int64)
    for _, g in rows.sort_values('boundary').groupby(['file','rate']):
        idx = g.index.to_numpy()
        assert len(idx) >= 2 and g.boundary.nunique() == len(idx)
        mapping[idx] = np.roll(idx, 1)
    assert not np.any(mapping == np.arange(len(rows)))
    assert rows.iloc[mapping].file.to_list() == rows.file.to_list()
    assert rows.iloc[mapping].rate.to_list() == rows.rate.to_list()
    return mapping


def train(path, data, truth, draws, arm, seed, definition, dev=None):
    if path and (path/'receipt.json').is_file():
        assert verify(path)['definition'] == definition
        return
    if path:
        path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = ScaleReadout().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.00065, weight_decay=.001)
    trace, validation = [], []
    start = perf_counter()
    batches = torch.as_tensor(draws, device=truth.device)
    for step, ids in enumerate(batches, 1):
        point, delta, state = model(data, ids, arm)
        error = (point-truth[ids]).square()
        opt.zero_grad(set_to_none=True)
        (error.mean()/UNIT**2).backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        output_grad = model.decoder[-1].weight.grad.norm()
        query_grad = model.query[0].weight.grad.norm()
        support_grad = model.context[0].weight.grad.norm()
        if step == 1:
            assert torch.equal(point, data.point[ids]) and output_grad > 0
        if step == 2:
            assert query_grad > 0 and support_grad > 0
        opt.step()
        values = (error.mean(), error[:, :, 0].mean(), error[:, :, :5].mean(), error[:, :, 5:15].mean(),
                  error[:, :, -5:].mean(), delta.square().mean(), state.var(), grad, output_grad, query_grad,
                  support_grad, delta.mean(2).abs().amax())
        trace.append([step, perf_counter()-start, *torch.stack(values).detach().cpu().tolist()])
        if path and step in STEPS:
            torch.save(model.state_dict(), path/f'step{step}.pt')
        if dev is not None and step % 48 == 0:
            held, panel, meta = dev
            issued, _ = predict(model, held, arm)
            err = (issued-panel.data['y']).square().mean((1,3,4)).cpu().numpy()
            leads = pd.DataFrame(err).groupby(meta.file.to_numpy()).mean().mean()
            validation.append([step, leads.mean(), leads.iloc[0], leads.iloc[:5].mean(),
                               leads.iloc[5:15].mean(), leads.iloc[-5:].mean()])
    assert np.isfinite(trace).all()
    if not path:
        print(f'{arm}: verified exact initial forecast and query, support and output gradients.', flush=True)
        return
    columns = ['step','seconds','mse','first','early5','middle10','late5','delta_energy','state_variance',
               'gradient','output_grad','query_grad','support_grad','temporal_mean_defect']
    log = pd.DataFrame(trace, columns=columns)
    assert log.temporal_mean_defect.max() < 2e-7
    log.to_csv(path/'train.csv', index=False)
    pd.DataFrame(validation, columns=columns[:1]+columns[2:7]).to_csv(path/'validation.csv', index=False)
    save_receipt(path, 'receipt.json', definition=definition, updates=len(draws), examples=draws.size,
                 distinct_training_windows=len(data), arm=arm, seed=seed,
                 parameters=sum(x.numel() for x in model.parameters()))


def restore(path, step, device='cuda'):
    weights = path/f'step{step}.pt'
    assert read_json(path/'receipt.json')['products'][weights.name] == sha_file(weights)
    model = ScaleReadout().to(device).eval()
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    return model


def run(seed, smoke):
    source = original_issued()
    supervise = load_supervision()
    assert source['rows'] == supervise['rows']
    roster = checked(CONTEXT, 'source_roster.csv')
    work = OUT/str(seed)
    registration = work/'definition.json'
    binding = dict(code=sha_file(__file__), model=sha_file(ROOT/'scale_readout.py'),
                   protocol=sha_file(ROOT/'READOUT_PROTOCOL.md'), context=sha_file(CONTEXT/'receipt.json'),
                   native=sha_file(NATIVE/'receipt.json'), labels=sha_file(TARGETS/'receipt.json'),
                   seed=seed, arms=list(ARMS), checkpoints=list(STEPS), folds=[list(g) for g in FOLDS])
    if not smoke:
        bank, hidden = MatchedWindows(), HiddenArchive()
        binding['held_source'] = bank.provenance
        work.mkdir(parents=True, exist_ok=True)
        if registration.exists():
            assert read_json(registration) == binding
        else:
            write(registration, binding)
    scored, action, schedules, pairs, fits = [], [], [], [], {}
    aux = verify(AUX)
    for fold, groups in enumerate(FOLDS):
        meta = roster[roster.fold.eq(fold)].reset_index(drop=True)
        pack, ids = load_context(fold, 'cuda')
        assert ids == meta.source_row.to_list() and set(meta.group).isdisjoint(groups)
        assert tensor_keys(pack.anchor) == meta.forecast_sha256.to_list()
        x, b = (source[k][ids].cuda() for k in ('x','native'))
        truth = supervise['y'][ids].cuda()
        assert tensor_keys(x) == meta.observed_sha256.to_list()
        train_mismatch = mismatch(meta)
        train_data = inputs(x, pack.anchor, b, x.new_tensor(meta.rate.to_numpy()), pack.pair, train_mismatch)
        draws = source_order(meta, seed+fold)
        if smoke:
            for arm in ARMS:
                train(None, train_data, truth, draws[:4], arm, seed, None)
            return
        _, _, _, held = batches(bank, hidden, fold, verify(COVERAGE), verify(BASIS), verify(EXPERTS))
        panel, item, point = next(q for q in held if q[0].scope == TAG)
        rows = panel.data['rows'].reset_index(drop=True)
        x_dev = panel.data['x']
        assert set(rows.file).isdisjoint(meta.file) and set(rows.group).issubset(groups)
        assert set(tensor_keys(x_dev)).isdisjoint(meta.observed_sha256)
        prepared = prepare(item, point, x_dev, auxiliary(fold, aux))
        held_mismatch = mismatch(rows)
        held_data = inputs(x_dev, point, panel.data['refs']['native'], x_dev.new_tensor(rows.rate.to_numpy()),
                           prepared.pair, held_mismatch)
        records(scored, panel, fold, ANCHOR_LABEL, 0, seed, point.cpu())
        for ref in REFERENCES:
            if ref in panel.references:
                records(scored, panel, fold, ref, 0, seed, panel.references[ref].cpu())
        schedules.append(pd.DataFrame(dict(fold=fold, step=np.repeat(np.arange(1,len(draws)+1),8),
                                           slot=np.tile(np.arange(8),len(draws)),
                                           source_row=meta.source_row.iloc[draws.flatten()].to_numpy())))
        for part, reg, perm in (('source',meta,train_mismatch),('held',rows,held_mismatch)):
            pairs.append(reg[['file','group','boundary','rate']].assign(fold=fold, part=part,
                            mismatched_boundary=reg.iloc[perm].boundary.to_numpy()))
        for arm in ARMS:
            key = f'{fold}/{arm}'
            path = work/key
            train(path, train_data, truth, draws, arm, seed, sha_file(registration), (held_data,panel,rows))
            fits[key] = sha_file(path/'receipt.json')
            for step in STEPS:
                issued, delta = predict(restore(path,step), held_data, arm)
                records(scored, panel, fold, arm, step, seed, issued.cpu())
                if step == STEPS[-1]:
                    diagnostics(action, panel, arm, fold, panel.data['y']-point, delta)
            print(f'Fold {fold}: {arm} fit {len(draws)} steps on {len(meta)} source windows and scored {len(rows)} held windows.',
                  flush=True)
    raw = with_columns(pd.DataFrame(scored))
    keys = ['scope','fold','file','origin','rate','seed','checkpoint','arm']
    assert not raw.duplicated(keys+['lead']).any() and raw.groupby(keys).lead.nunique().eq(20).all()
    raw.to_csv(work/'physical_leads.csv.gz', index=False, compression=GZIP)
    pd.concat(action).to_csv(work/'action_leads.csv.gz', index=False, compression=GZIP)
    pd.concat(schedules).to_csv(work/'draws.csv.gz', index=False, compression=GZIP)
    pd.concat(pairs).to_csv(work/'mismatch.csv', index=False)
    save_receipt(work, 'receipt.json', definition=sha_file(registration), fits=fits, updates=len(fits)*STEPS[-1],
                 native_denoises=0, new_confirmation_opened=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(42,7,109), default=42)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.seed, args.smoke)
