"""Compare all registered cutoffs and audit the full first-passage trajectories."""
import numpy as np
import pandas as pd

from .data import HERE, RESULT, ROLES, SEEDS, read
from .experiment import run_id
from .summary import paired

KEYS = ['role', 'model_seed', 'file', 'window', 'draw']


def read_panel(folder, kind):
    parts = [pd.read_csv(folder/f'{role}-{seed}-{kind}.csv.gz', float_precision='round_trip')
             for role in ROLES for seed in SEEDS]
    return pd.concat(parts, ignore_index=True)


def check_traces(folder, epsilon, draws):
    trace = pd.read_csv(folder/'trace.csv.gz', float_precision='round_trip')
    accepted = trace.loc[trace.event.isin(['initial', 'accept'])].copy()
    paths = accepted.groupby(KEYS, sort=False)
    assert (paths.cumcount() == accepted.accepted_updates).all()
    prior = paths.physical_history_mse.shift()
    advances = accepted.event.eq('accept')
    assert (accepted.loc[advances, 'physical_history_mse'] < prior[advances]).all()
    assert (prior[advances] > epsilon).all()
    first = paths.head(1).set_index(KEYS).sort_index()
    last = paths.tail(1).set_index(KEYS).sort_index()
    tab = draws.set_index(KEYS, verify_integrity=True).sort_index()
    assert first.index.equals(tab.index) and last.index.equals(tab.index)
    np.testing.assert_array_equal(first.physical_history_mse, tab.initial_history_mse)
    np.testing.assert_array_equal(last.physical_history_mse, tab.stop_history_mse)
    np.testing.assert_array_equal(last.accepted_updates, tab.updates)
    np.testing.assert_array_equal(tab.reached, tab.stop_history_mse <= epsilon)
    trial_counts = trace[trace.event.isin(['accept','reject'])].groupby(KEYS).size()
    np.testing.assert_array_equal(trial_counts.reindex(tab.index, fill_value=0), tab.trials)
    for name in ('threshold', 'low', 'fixed', 'simple', 'raw', 'b1_published'):
        np.testing.assert_array_equal(tab[name+'_mse'], (tab[name+'_u']+tab[name+'_v'])/2)
    np.testing.assert_array_equal(tab.loc[tab.reached & (tab.updates==0),'threshold_mse'],
                                  tab.loc[tab.reached & (tab.updates==0),'low_mse'])
    return len(trace)


def count_outcomes(valid, improves):
    return dict(improved=int((valid & improves).sum()),
                reached_not_improved=int((valid & ~improves).sum()),
                not_reached=int((~valid).sum()))


def main():
    rng = np.random.default_rng(610501)
    pooled_rng = np.random.default_rng(610502)
    thresholds = sorted(read(HERE/'thresholds.json')['epsilon_physical'])
    coverage, pairs, outcomes, audits = [], [], [], []
    draw_tables, ensemble_tables = [], []
    fixed = None
    previous = None
    settings = read(HERE/'settings.json')
    for e in thresholds:
        folder = RESULT/run_id(e)
        draws = read_panel(folder,'draws')
        ensembles = read_panel(folder,'ensembles')
        by_key = draws.set_index(KEYS,verify_integrity=True).sort_index()
        controls = ['noise_seed','z0_sha','initial_history_mse']
        controls += [name+axis for name in ('low','fixed','raw','simple','b1_published')
                     for axis in ('_u','_v','_mse')]
        if fixed is None:
            fixed = by_key[controls]
        else:
            pd.testing.assert_frame_equal(fixed,by_key[controls],check_exact=True)
            assert (by_key.reached | ~previous.reached).all()
            assert (by_key.updates <= previous.updates).all()
        previous = by_key[['reached','updates']]
        n_trace = check_traces(folder,e,draws)
        assert (draws.epsilon == e).all() and (draws.updates <= settings['max_updates']).all()
        assert np.isfinite(draws.select_dtypes(include='number').to_numpy()).all()
        assert (draws.path_seconds_to_stop >= draws.refine_seconds).all()
        valid_window = draws.groupby(KEYS[:-1]).reached.agg(['all','sum','size'])
        initially = draws.assign(at_entry=draws.reached & (draws.updates==0)).groupby(KEYS[:-1]).at_entry.all()
        ens = ensembles.set_index(KEYS[:-1],verify_integrity=True).sort_index()
        assert (valid_window['size']==4).all() and valid_window.index.equals(ens.index)
        np.testing.assert_array_equal(valid_window['all'],ens.all_four)
        np.testing.assert_array_equal(valid_window['sum'],ens.reached_draws)
        ens['at_entry'] = initially
        ensembles = ens.reset_index()
        scores = [model+'_'+metric for model in ('threshold','low','fixed','simple')
                  for metric in ('mse','u','v')]
        draws['outcome_both'] = np.select(
            [~draws.reached, (draws.threshold_mse < draws.low_mse) & (draws.threshold_mse < draws.fixed_mse)],
            ['not_reached','reached_improved_both'], default='reached_not_improved_both')
        draw_tables.append(draws[['epsilon',*KEYS,'history_start','forecast_start','noise_seed',
            'initial_history_mse','stop_history_mse','updates','trials','status','reached','path_seconds_to_stop',
            *scores,'outcome_low','outcome_fixed','outcome_both']])
        ensembles['epsilon'] = e
        ensemble_tables.append(ensembles[['epsilon',*KEYS[:-1],'reached_draws','all_four','at_entry',
                                          *scores,'outcome_low','outcome_fixed']])
        audits.append(dict(epsilon=e,draws=len(draws),ensembles=len(ens),trace_events=n_trace,
                           files_by_role=draws.groupby(['role','file']).ngroups,
                           immediate_equal_low=int((draws.reached & (draws.updates==0)).sum()),
                           nonfinite_scores=0,controls_equal_across_thresholds=True))
        for role in ['all_roles',*ROLES]:
            d = draws if role=='all_roles' else draws.loc[draws.role==role]
            q = ensembles if role=='all_roles' else ensembles.loc[ensembles.role==role]
            hit = d.reached
            at_entry = hit & (d.updates==0)
            later = hit & ~at_entry
            coverage.append(dict(epsilon=e,role=role,paths=len(d),entry=int(at_entry.sum()),later=int(later.sum()),
                reached=int(hit.sum()),rate=hit.mean(),not_reached=int((~hit).sum()),
                windows=len(q),all_four=int(q.all_four.sum()),four_rate=q.all_four.mean(),
                all_four_at_entry=int(q.at_entry.sum()),budget_misses=int((d.status=='update_budget').sum()),
                median_updates_later=d.loc[later,'updates'].median(),
                median_seconds_all=d.path_seconds_to_stop.median(),median_seconds_later=d.loc[later,'path_seconds_to_stop'].median(),
                median_initial_mse=d.initial_history_mse.median(),median_stop_mse=d.stop_history_mse.median()))
            for unit,tab,valid,entry in [('draw',d,hit,at_entry),('ensemble',q,q.all_four,q.at_entry)]:
                better_low = tab.threshold_mse < tab.low_mse
                better_fixed = tab.threshold_mse < tab.fixed_mse
                for name,improves in [('low',better_low),('fixed',better_fixed),('both',better_low&better_fixed)]:
                    outcomes.append(dict(epsilon=e,role=role,unit=unit,control=name,
                                         **count_outcomes(valid,improves)))
                for scope,sub in [('all',tab),('reached',tab[valid]),('after_update',tab[valid & ~entry])]:
                    for ctrl in ('low','fixed','simple'):
                        info = paired(sub,ctrl,pooled_rng if role=='all_roles' else rng)
                        gain = sub[ctrl+'_mse']-sub.threshold_mse
                        uv = sub.groupby('file')[['threshold_u','threshold_v',ctrl+'_u',ctrl+'_v']].mean().mean()
                        pairs.append(dict(epsilon=e,role=role,unit=unit,scope=scope,control=ctrl,n=len(sub),
                            improved=int((gain>0).sum()),equal=int((gain==0).sum()),worse=int((gain<0).sum()),
                            threshold_u=uv.threshold_u,threshold_v=uv.threshold_v,control_u=uv[ctrl+'_u'],
                            control_v=uv[ctrl+'_v'],**info))
    for name, rows in [('coverage',coverage),('paired',pairs),('outcomes',outcomes),('audit',audits)]:
        pd.DataFrame(rows).to_csv(RESULT/f'sweep-{name}.csv',index=False)
    pd.concat(draw_tables,ignore_index=True).to_csv(RESULT/'sweep-draws.csv.gz',index=False)
    pd.concat(ensemble_tables,ignore_index=True).to_csv(RESULT/'sweep-ensembles.csv.gz',index=False)


if __name__ == '__main__':
    main()
