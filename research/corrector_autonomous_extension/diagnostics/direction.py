"""Measure geometric limits of amplitude changes to the frozen Motion direction."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from reliability.backbone import configure
from research.corrector_autonomous_extension.data import (
    CACHE, OUT, RAW, ROOT, atomic_json, dev, loader, previous, read_json, sha, subset,
)
from research.corrector_autonomous_extension.evaluation import load, output
from research.corrector_cross_window_spacetime.scoring import paired


def directional_losses(residual, prediction):
    """Return MSE per case and lead for the origin, prediction, line and ray."""
    q = prediction.double()
    r = residual.double()
    energy = r.square().sum(1)
    norm = q.square().sum(1)
    dot = (r*q).sum(1)
    cross = r[:, 0]*q[:, 1] - r[:, 1]*q[:, 0]
    denominator = torch.where(norm > 0, norm, 1.)
    # At q=0, the only attainable vector is zero, even with arbitrary magnitude.
    line = torch.where(norm > 0, cross.square()/denominator, energy)
    ray = torch.where(dot > 0, line, energy)
    torch.testing.assert_close(ray, energy-dot.clamp_min(0).square()/denominator,
                               atol=1e-14, rtol=1e-12)
    actual = (r-q).square().sum(1)
    assert (actual >= ray-1e-14).all() and (ray >= line-1e-14).all()
    return torch.stack([v.mean((-1, -2))/2 for v in (energy, actual, line, ray)], -1)


def shared_amplitude_floors(r, q, past):
    """Nonnegative ray projection with paired times or 2x2 tied amplitudes."""
    q = q.double()
    energy = r.square().sum(1)
    dot = (r*q).sum(1)
    norm = q.square().sum(1)

    def floor(group):
        pooled_dot, pooled_norm = group(dot), group(norm)
        # Each group has the same size. Its mean best-explained energy
        # is positive_dot(mean)^2 / mean_prediction_energy.
        explained = pooled_dot.clamp_min(0).square()/torch.where(pooled_norm > 0, pooled_norm, 1.)
        return (energy.mean((1, 2, 3)) - explained.flatten(1).mean(1))/2

    def adjacent_times(a):
        return a.unflatten(1, (-1, 2)).mean(2)

    def adjacent_pixels(a):
        return torch.nn.functional.avg_pool2d(a, kernel_size=2, stride=2)

    past_ray = directional_losses(r, past)[:, :, 3].mean(1)
    return torch.stack([floor(adjacent_times), floor(adjacent_pixels), past_ray], -1)


def check_geometry():
    r = torch.tensor([[1., 0.], [1., 0.], [0., 2.], [2., 0.]], dtype=torch.float64)
    q = torch.tensor([[2., 0.], [-1., 0.], [1., 0.], [0., 0.]], dtype=torch.float64)
    values = directional_losses(r[:, :, None, None, None], q[:, :, None, None, None])
    expected = torch.tensor([[0., 0.], [0., .5], [2., 2.], [2., 2.]], dtype=r.dtype)
    torch.testing.assert_close(values[:, 0, 2:], expected)
    # Eight collinear vectors with distinct amplitudes 0..7. Pairing times
    # leaves variance 4, while tying four spatial sites leaves variance 1.25.
    r = torch.zeros(1, 2, 2, 2, 2, dtype=torch.float64)
    r[:, 0] = torch.arange(8).reshape(2, 2, 2)
    q = torch.zeros_like(r)
    q[:, 0] = 1.
    shared = shared_amplitude_floors(r, q, -q[:, :, :1])
    torch.testing.assert_close(shared, r.new_tensor([[2., .625, 8.75]]))



@torch.inference_mode()
def run():
    configure()
    check_geometry()
    frozen = read_json(OUT/'FROZEN.json')
    audit = read_json(OUT/'artifact_audit.json')
    assert sha(OUT/'FROZEN.json') == audit['freeze_sha256']
    inputs = ('scores.csv', 'leads.csv', 'trajectories.csv', 'fit_Motion.json',
              'native_releases_development_extended.json')
    assert all(sha(OUT/name) == audit['files'][name] for name in inputs)
    row = read_json(OUT/'fit_Motion.json')['rows'][-1]
    assert row['step'] == 2000 and sha(ROOT/row['path']) == frozen['weights'][row['path']] == row['sha256']
    # Restore in scratch so that cached Native metadata cannot overwrite the release.
    with TemporaryDirectory(dir=CACHE) as temp:
        loader.OUT, loader.CACHE = Path(temp), CACHE
        study = loader.Study(RAW)
        _, data = dev(study)
        assert sha(loader.OUT/'native_releases_development_extended.json') == audit['files'][inputs[-1]]
        model = load('Motion', row, data.p.device)
        chunks = []
        shared_chunks = []
        for start in range(0, len(data.cases), 8):
            batch = subset(data, list(range(start, min(start+8, len(data.cases)))))
            q = output('Motion', model, study, batch)
            r = batch.y.double()-batch.p.double()
            chunks.append(directional_losses(r, q).cpu().numpy())
            past = batch.x[:, :, -1:].double()-batch.previous_p[:, :, -1:].double()
            shared_chunks.append(shared_amplitude_floors(r, q, past).cpu().numpy())
    window = np.concatenate(chunks)
    track_groups = previous.groups(data.cases)
    assert window.shape == (492, 20, 4) and len(track_groups) == 12
    by_track = {f: window[ids].mean(0) for f, ids in track_groups.items()}
    shared_windows = np.concatenate(shared_chunks)
    shared_tracks = {f: shared_windows[ids].mean(0) for f, ids in track_groups.items()}
    paired_time, spatial_block, previous_ray = np.mean(list(shared_tracks.values()), axis=0)
    leads = np.mean(list(by_track.values()), axis=0)
    total = leads.mean(0)
    scope = 'development_extended'
    def published(table, arm):
        return [r for r in previous.read_csv(OUT/(table+'.csv')) if r['split'] == scope and r['arm'] == arm]
    reference = float(published('scores', 'Simple-2000')[0]['mse'])
    old_leads = sorted(published('leads', 'Motion'), key=lambda v: int(v['lead']))
    np.testing.assert_allclose(leads[:, :2], [[float(v['native_mse']), float(v['mse'])] for v in old_leads],
                               atol=1e-11, rtol=0)
    for v in published('trajectories', 'Motion'):
        assert abs(by_track[v['trajectory']][:, 1].mean()-float(v['mse'])) < 1e-11
    score = published('scores', 'Motion')[0]
    n, c, u = (float(score[k]) for k in ('native_mse', 'C', 'U'))
    floors = dict(global_scalar=n-c*c/u,
                  per_lead_scalar=np.mean([float(v['native_mse'])-float(v['C'])**2/float(v['U']) for v in old_leads]),
                  adjacent_leads_nonnegative=paired_time, spatial_2x2_nonnegative=spatial_block,
                  pointwise_nonnegative=float(total[3]), pointwise_signed=float(total[2]))
    for tied in (paired_time, spatial_block):
        assert total[3] <= tied + 1e-15 and tied <= total[1]+1e-15
    assert floors['pointwise_signed'] <= floors['pointwise_nonnegative'] <= total[1]
    assert floors['pointwise_signed'] <= floors['per_lead_scalar'] <= floors['global_scalar'] <= total[1]
    controls = {v['trajectory']: float(v['mse']) for v in published('trajectories', 'Simple-2000')}
    ordered = sorted(by_track)
    baseline = np.array([controls[f] for f in ordered])
    assert abs(baseline.mean()-reference) < 1e-15
    ray_by_track = np.array([by_track[f][:, 3].mean() for f in ordered])
    ray_interval = paired(ray_by_track, baseline)
    report = dict(scope=scope, windows=len(window), tracks=len(by_track), leads=20, parent_freeze_sha256=audit['freeze_sha256'],
                  checkpoint_sha256=row['sha256'], simple_mse=reference, target_mse=reference/2,
                  actual_motion_mse=float(total[1]), actual_reduction_pct=100*(1-total[1]/reference),
                  necessary_pooled_cosine=float(np.sqrt(1-reference/(2*n))), actual_pooled_cosine=c/np.sqrt(n*u),
                  floor_mse=floors, maximum_reduction_pct={k:100*(1-v/reference) for k, v in floors.items()},
                  last_observed_residual_ray_mse=previous_ray,
                  last_observed_residual_maximum_reduction_pct=100*(1-previous_ray/reference),
                  required_fraction_of_available_ray_gain=(total[1]-reference/2)/(total[1]-total[3]),
                  ray_upper_bound_interval_pct=[ray_interval['lower_pct'], ray_interval['upper_pct']],
                  tracks_whose_ray_bound_exceeds_target=int(np.count_nonzero(ray_by_track < baseline/2)),
                  shared_columns=['adjacent_leads_nonnegative','spatial_2x2_nonnegative','last_observed_residual_ray'],
                  shared_per_trajectory={f: v.tolist() for f, v in shared_tracks.items()},
                  columns=['native_mse','motion_mse','pointwise_signed_lower_bound','pointwise_nonnegative_lower_bound'],
                  per_lead=leads.tolist(), per_trajectory={f: v.mean(0).tolist() for f, v in by_track.items()},
                  optimizer_updates=0, inference_strength=1., historical_scoring=False,
                  scope_note='Target-aware geometric bounds for this frozen direction on development, not issued predictions.')
    dest = OUT/'diagnostics'
    dest.mkdir(exist_ok=True)
    atomic_json(dest/'motion_direction.json', report)
    print('MSE', float(total[1]), 'GEOMETRIC BOUNDS', report['maximum_reduction_pct'], flush=True)


if __name__ == '__main__':
    run()
