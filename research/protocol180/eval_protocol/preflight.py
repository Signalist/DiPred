"""Verify baseline outputs, sampling receipts, training weights and role isolation before init."""
from .search import *
def main():
    registry=load(PROTOCOL/'episodes.json')
    seen={};stages={}
    for r in registry:
        key=(r['domain'],r['file'])
        if key in stages:assert stages[key]==r['stage']
        stages[key]=r['stage']
        assert r['initial'] not in seen;seen[r['initial']]=key
    audits={};checked=0
    for task in ('A','B'):
        lock=load(PROTOCOL/(task+'-reference.json'))
        scores=pd.read_csv(PROTOCOL/(task+'-selection.csv'))
        for arm,cfg in lock['configs'].items():
            for seed in SEEDS:
                f=CACHE/'baselines'/task/arm/str(seed)
                assert digest(f/'model.pt')==lock['weights'][arm+'/'+str(seed)]
                val=verify_archive(task,'inner',f/'inner',cfg['writeback'])
                expected=scores[(scores.arm==arm)&(scores.seed==seed)].iloc[0]
                np.testing.assert_allclose(val.values,expected[val.index].to_numpy(float),rtol=1e-10)
                checked+=9*len(episodes('inner'))
        audits[task]=dict(baselines=list(lock['configs']),reference=lock['reference'],seeds=SEEDS)
    save(PROTOCOL/'preflight.json',dict(trajectories=len(stages),initial_hashes=len(seen),
                                       verified_baseline_blocks=checked,roles_disjoint=True,tasks=audits))
if __name__=='__main__':main()
