"""Build paired physical scores, per-lead tables and 5:2 figures from a sealed run."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .data import CFG, digest, read_json
from .evaluate import key

NATIVE = 'Native'
PUBLISHED = 'SimpleRes-published'
PRIMARY = {NATIVE: 'native', **CFG['primary_schedules'], PUBLISHED: 'direct'}
SEEDS = CFG['seed_order']


def save_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def improvement(value, reference):
    return 100 * (1 - value / reference)


def trajectory_values(errors, cases):
    groups = {}
    for index, case in enumerate(cases):
        groups.setdefault(case['file'], []).append(index)
    return np.stack([errors[idx].mean(axis=0) for idx in groups.values()])


def parse_scores(path):
    with np.load(path) as archive:
        result = {k: archive[k].astype(np.float64) for k in archive.files}
    if any(value.shape[1:] != (20, 2) or not np.isfinite(value).all() for value in result.values()):
        raise ValueError(f'Invalid physical score arrays in {path}')
    return result


def score_tables(source, dest):
    leads, summaries, comparisons = [], [], []
    for role in ('selection', 'assessment'):
        score = parse_scores(source / f'{role}-scores.npz')
        cases = read_json(source / f'cache-{role}.json')['cases']
        raw = {name: trajectory_values(value, cases) for name, value in score.items()}

        def mean_seeds(method, schedule):
            if method == NATIVE:
                return raw[NATIVE]
            return np.mean([raw[key(s, method, schedule)] for s in SEEDS], axis=0)

        base = raw[NATIVE].mean((0, 2))
        all_variants = [(NATIVE, 'native')]
        for name in score:
            if name.startswith(f'{SEEDS[0]}/'):
                _, method, schedule = name.split('/')
                all_variants.append((method, schedule))
        for method, schedule in all_variants:
            variants = [('mean', mean_seeds(method, schedule))]
            if method != NATIVE:
                variants.extend((seed, raw[key(seed, method, schedule)]) for seed in SEEDS)
            for seed, errors in variants:
                ref = (mean_seeds('SimpleRes', 'direct') if seed == 'mean'
                       else raw[key(seed, 'SimpleRes', 'direct')]).mean((0, 2))
                curve = errors.mean((0, 2))
                primary = PRIMARY[method] == schedule
                for idx, point in enumerate(curve):
                    leads.append(dict(role=role, method=method, schedule=schedule, seed=seed, primary=primary,
                                      lead=idx + 1, mse=point, mse_u=errors[:, idx, 0].mean(),
                                      mse_v=errors[:, idx, 1].mean(), native_mse=base[idx],
                                      correction_rate_pct=improvement(point, base[idx]),
                                      gain_vs_simpleres_pct=improvement(point, ref[idx])))
                summaries.append(dict(role=role, method=method, schedule=schedule, seed=seed, primary=primary,
                                      mse20=curve.mean(), endpoint_mse=curve[-1],
                                      correction_rate_pct=improvement(curve.mean(), base.mean()),
                                      gain_vs_simpleres_pct=improvement(curve.mean(), ref.mean())))

        pairs = [(method, PRIMARY[method], ref, PRIMARY[ref])
                 for method in CFG['primary_schedules'] if method != 'SimpleRes'
                 for ref in (NATIVE, 'SimpleRes', PUBLISHED)]
        pairs += [(method, PRIMARY[method], ref, PRIMARY[ref])
                  for method in ('DY-path-frozen-I', 'DY-path-joint') for ref in ('DY-endpoint', 'IF-single')]
        pairs += [(method, schedule, method, 'single')
                  for method in CFG['primary_schedules'] if method != 'SimpleRes'
                  for schedule in ('sparse', 'dense')]
        rng = np.random.default_rng(423107)
        bootstrap = rng.integers(0, len(raw[NATIVE]), (CFG['paired_bootstrap_samples'], len(raw[NATIVE])))
        for method, schedule, ref, ref_schedule in pairs:
            error = mean_seeds(method, schedule).mean((1, 2))
            anchor = mean_seeds(ref, ref_schedule).mean((1, 2))
            resamples = improvement(error[bootstrap].mean(1), anchor[bootstrap].mean(1))
            low, high = np.quantile(resamples, (0.025, 0.975))
            comparisons.append(dict(role=role, method=method, schedule=schedule, reference=ref,
                                    reference_schedule=ref_schedule, trajectories=len(error),
                                    gain_pct=improvement(error.mean(), anchor.mean()), low95_pct=low, high95_pct=high))
    save_csv(dest / 'per_frame.csv', leads)
    save_csv(dest / 'scores.csv', summaries)
    save_csv(dest / 'paired.csv', comparisons)
    return leads


def diagnostic_tables(source, dest):
    diagnostics = read_json(source / 'validation-diagnostics.json')
    oracle, rounds, perturbations, gradients = [], [], [], []
    for label, d in diagnostics.items():
        seed, method = label.split('/')
        for kind, curve in d['curves'].items():
            for lead, mse in enumerate(curve, 1):
                oracle.append(dict(seed=seed, method=method, endpoint_input=kind, lead=lead, physical_mse=mse))
        for row in d.get('rounds', []):
            rounds.append(dict(seed=seed, method=method, **row))
        if 'endpoint_perturbation' in d:
            perturbations.append(dict(seed=seed, method=method, **d['endpoint_perturbation']))
        if 'gradient' in d:
            g = d['gradient']
            for lead, norm in zip(g['f_call_leads'], g['endpoint_gradient_l2']):
                gradients.append(dict(seed=seed, method=method, middle_lead=g['middle_lead'], f_call_lead=lead,
                                      endpoint_gradient_l2=norm, first_f_bias_vjp_l2=g['first_f_bias_vjp_l2'],
                                      shared_f_bias_gradient_l2=g['shared_f_bias_gradient_l2'],
                                      interpolator_bias_gradient_l2=g.get('i_bias_gradient_l2')))
    save_csv(dest / 'oracle.csv', oracle)
    save_csv(dest / 'validation_rounds.csv', rounds)
    save_csv(dest / 'validation_endpoint_swap.csv', perturbations)
    save_csv(dest / 'validation_gradient.csv', gradients)


def cost_tables(source, dest):
    timings = read_json(source / 'costs.json')
    infer = []
    for label, result in timings.items():
        seed, method, schedule = ('shared', NATIVE, 'native') if label == NATIVE else label.split('/')
        infer.append(dict(seed=seed, method=method, schedule=schedule, parameters=result['parameters'],
                          native_denoiser_calls=result.get('native_denoiser_calls', 0),
                          f_calls=result.get('f_calls', 0), i_decoder_batches=result.get('i_decoder_batches', 0),
                          i_learned_leads=result.get('i_learned_leads', 0),
                          context_encoders=result.get('context_encoders', 0), direct_calls=result.get('direct_calls', 0),
                          timing_batch=result['batch'], batch_median_ms=result['batch_median_ms'],
                          batch_p10_ms=result['batch_p10_ms'], batch_p90_ms=result['batch_p90_ms'],
                          ms_per_window=result['ms_per_window']))
    save_csv(dest / 'inference_cost.csv', infer)
    fit = []
    for seed in SEEDS:
        receipt = read_json(source / 'formal' / str(seed) / 'fit.json')
        for method, data in receipt['methods'].items():
            reference = method == 'SimpleRes'
            fit.append(dict(seed=seed, method=method, params=data['parameters'],
                            trainable_fork_params=data['trainable_fork_parameters'],
                            stage_a_updates=0 if reference else receipt['stage_A']['steps'],
                            stage_a_seconds=0 if reference else receipt['stage_A']['seconds'],
                            stage_b_updates=0 if reference else receipt['stage_B']['steps'],
                            stage_b_seconds=0 if reference else receipt['stage_B']['seconds'],
                            fork_seconds=sum(row['seconds'] for row in data['candidates']),
                            optimizer_steps=data['optimizer_steps'],
                            selected_steps=data['selected_checkpoint_steps'], windows_seen=data['windows_seen'],
                            total_seconds=data['seconds']))
    save_csv(dest / 'training_cost.csv', fit)


def plots(dest, rows):
    choices = {method: [row for row in rows if row['method'] == method and row['primary']
                        and row['seed'] == 'mean' and row['role'] == 'assessment'] for method in PRIMARY}
    colors = dict(zip(PRIMARY, ('#505660', '#92702d', '#477c94', '#aa573b', '#694aa1', '#008868', '#9a9ea6')))
    for field, ylabel, name in [('mse', 'Physical MSE (×10⁻⁶)', 'lead_mse.png'),
                                ('correction_rate_pct', 'Correction rate vs. DiPred (%)', 'lead_correction_rate.png')]:
        fig, ax = plt.subplots(figsize=(10, 4), dpi=160)
        for method, points in choices.items():
            scale = 1e6 if field == 'mse' else 1
            ax.plot([p['lead'] for p in points], [p[field] * scale for p in points],
                    label=method, color=colors[method], linestyle='--' if method in (NATIVE, PUBLISHED) else '-',
                    linewidth=1.6, marker='o', markersize=2.6)
        ax.set(xlabel='Forecast lead', ylabel=ylabel, xticks=range(1, 21), xlim=(0.8, 20.2))
        ax.grid(axis='y', alpha=0.22)
        ax.spines[['top', 'right']].set_visible(False)
        if field == 'mse':
            ax.legend(loc='upper left', fontsize=8, ncol=2, frameon=False)
        else:
            ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.26), fontsize=8, ncol=4, frameon=False)
            fig.subplots_adjust(bottom=0.30)
        fig.savefig(dest / name)
        plt.close(fig)


def verify_inputs(source):
    assessment = read_json(source / 'assessment.json')
    for label, name in (('freeze_sha256', 'freeze.json'), ('scores_sha256', 'assessment-scores.npz'),
                        ('costs_sha256', 'costs.json')):
        if assessment[label] != digest(source / name):
            raise ValueError(f'Changed assessment artifact {name}')
    validation = read_json(source / 'validation.json')
    if read_json(source / 'freeze.json')['validation_sha256'] != digest(source / 'validation.json'):
        raise ValueError('Changed validation receipt')
    for label, name in (('scores_sha256', 'selection-scores.npz'),
                        ('diagnostics_sha256', 'validation-diagnostics.json')):
        if validation[label] != digest(source / name):
            raise ValueError(f'Changed validation artifact {name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    verify_inputs(args.source)
    leads = score_tables(args.source, args.dest)
    diagnostic_tables(args.source, args.dest)
    cost_tables(args.source, args.dest)
    plots(args.dest, leads)


if __name__ == '__main__':
    main()
