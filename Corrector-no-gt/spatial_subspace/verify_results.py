"""Assert that every declared development policy scored the same complete set of releases."""
import json
import numpy as np
import pandas as pd
from flow import cases
from .common import OUT, WEIGHTS


def run():
    cases_dev = cases('development', [400, 40], 400)
    trajectories = {(r['file'], r['start']) for r in cases_dev}
    assert len(trajectories) == 24
    names = [(name, seed) for seed in [42, 109] for arm in 'ABCDE'
             for name in [arm, arm + '_lock']]
    names += [(arm, 42) for arm in ['native', 'analogsplit', 'analogdiagonal']]
    names += [(f'{axis}_{obj}_{mode}', 42) for axis, obj in
              [('project','raw'), ('project','remaining'), ('location','remaining')]
              for mode in ['prior', 'estimated', 'pooled', 'shrink']]
    names += [(f'location_remaining_{mode}', 42) for mode in ['shrinkprior','shrinkpooled']]
    max_error = 0.
    for name, seed in names:
        frames = pd.read_csv(OUT / f'frames_{name}_{seed}.csv')
        wins = pd.read_csv(OUT / f'windows_{name}_{seed}.csv')
        assert len(frames) == 9600 and len(wins) == 480, (name, seed)
        for table, key, levels in [(frames,'lead',range(1,401)),(wins,'first',range(1,401,20))]:
            assert set(zip(table.file,table.start)) == trajectories
            assert not table.duplicated(['file','start',key]).any()
            assert set(table[key]) == set(levels)
            assert np.isfinite(table.select_dtypes(include=np.number)).all().all()
            assert (table['name'] == name).all() and (table.seed == seed).all()
        np.testing.assert_allclose(frames.mse, (frames.u_mse+frames.v_mse)/2, rtol=2e-6)
        np.testing.assert_allclose(wins.mse, wins.mean_error + wins.fluct_error, rtol=2e-6)
        max_error = max(max_error, abs(wins.mse - wins.mean_error - wins.fluct_error).max())
        frames['first'] = 1 + (frames.lead-1)//20*20
        keys = ['file','start','first']
        grouped = frames.groupby(keys).mse.mean()
        np.testing.assert_allclose(grouped, wins.set_index(keys).mse.reindex(grouped.index), rtol=2e-6)
        if name.endswith('_lock'):
            assert wins.delta_mean.max() < 1e-16
    for seed in [42,109]:
        for arm in 'ABCDE':
            log = pd.read_csv(OUT/f'training_{arm}_{seed}.csv')
            assert list(log.step) == list(range(200,900))
            assert (WEIGHTS/f'{arm}_{seed}.pt').is_file()
        common_states = pd.read_csv(OUT/f'predicted_subspaces_{seed}.csv')
        assert len(common_states) == 24*10*5 and common_states.valid.min() > 0.
    for name, nwins in [('offline_projection',20), ('offline_location',5)]:
        data = pd.read_csv(OUT/f'{name}.csv')
        assert len(data) == 24*nwins*2*3*8
        assert set(zip(data.file,data.start)) == trajectories
    info = dict(policies_and_seeds=len(names), development_files=12, starts_per_file=2,
                frames_each=9600, windows_each=480, training_seeds=[42,109],
                max_mse_decomposition_error=max_error, frame_window_agreement=True,
                locked_block_means_verified=True, offline_projection_tables_complete=True)
    (OUT/'result_checks.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__ == '__main__':
    run()
