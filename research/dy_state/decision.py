"""Choose follow-up diagnostics using only the cross-Re selection trajectories."""
import numpy as np
import pandas as pd

from ..dy_residual.data import save_json
from .common import CFG,OUT


def decide():
    root = OUT/'cross'
    rows = pd.read_csv(root/'selected-trajectory-lead.csv.gz')
    rows = rows[(rows.role=='selection') & (rows.src=='Native')]
    paths = rows[((rows.arm.str.endswith('single')) & (rows.dst=='F1')) |
                 ((rows.arm.str.endswith('loop')) & (rows.dst=='F4'))]
    errors = paths.pivot_table(index='file',columns='arm',values='after')
    errors['Native'] = paths.groupby('file').before.mean()
    errors['SimpleRes'] = rows[rows.dst=='SimpleRes'].groupby('file').after.mean()
    draws = np.random.default_rng(CFG['bootstrap_seed']).integers(len(errors),size=(CFG['bootstrap_draws'],len(errors)))
    def compare(arm,ref):
        a,b = errors[arm].values,errors[ref].values
        ci = np.percentile(100*(1-a[draws].mean(1)/b[draws].mean(1)),[2.5,97.5])
        return dict(gain=100*(1-a.mean()/b.mean()),low95=ci[0],high95=ci[1])
    bypass = {mode:compare('noB-'+mode,'B-'+mode) for mode in ('single','loop')}
    native = {arm:compare(arm,'Native') for arm in errors if arm!='Native'}
    record = dict(bypass_B=bypass,vs_native=native,
                  test_state_source=any(r['low95']>0 for r in bypass.values()),
                  test_same_re=all(r['low95']<=0 for r in native.values()),
                  selection_files=list(errors.index),seeds=CFG['seeds'])
    save_json(root/'followup.json',record)
    print(record,flush=True)


if __name__ == '__main__':
    decide()
