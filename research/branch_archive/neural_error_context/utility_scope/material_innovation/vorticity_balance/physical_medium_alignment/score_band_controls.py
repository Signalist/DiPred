"""Separate medium-specific direction alignment from differing action-to-error scale."""

from pathlib import Path

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from audit_directions import OUT as AUDIT
from fit_horizon_state import save_receipt, verify
from physical_fields import KEYS, ROOT, SCOPES
from score_components import checked
from score_external import GZIP

DEST = ROOT/'band_controls'
COLS = ('actual_gain','absolute_match_gain','relative_match_gain','bounded_oracle')


def equalize(data):
    join = [*KEYS,'view','band','lead_block','lead_count','space','arm']
    measured,numerical = (data[data.scope.eq(k)] for k in SCOPES)
    table = measured.merge(numerical,on=join,validate='one_to_one',suffixes=('_piv','_cfd'))
    assert len(table)*2==len(data)
    radii = {s:table[f'action_energy_{s}'] for s in ('piv','cfd')}
    risk = {s:table[f'reference_mse_{s}'] for s in ('piv','cfd')}
    assert min(radii['piv'].min(),radii['cfd'].min())>0
    absolute = (radii['piv']*radii['cfd']).pow(.5)
    relative = (radii['piv']/risk['piv']*radii['cfd']/risk['cfd']).pow(.5)
    outputs=[]
    for medium in ('piv','cfd'):
        alignment = table[f'twice_alignment_{medium}']
        base = table[join].assign(medium=medium, reference_mse=risk[medium],
              normal_action_energy=radii[medium], cross_absolute_energy=absolute,
              cross_risk_scaled_energy=relative*risk[medium],
              actual_gain=table[f'signed_gain_{medium}'],bounded_oracle=table[f'bounded_oracle_{medium}'])
        for name, power in (('absolute_match_gain',absolute),('relative_match_gain',relative*risk[medium])):
            base[name] = alignment*(power/radii[medium]).pow(.5)-power
        outputs.append(base)
    return pd.concat(outputs,ignore_index=True)


def total_gain(data):
    case = [*KEYS,'medium','view','space','arm']
    raw = data.copy()
    unit = np.where(raw.view.eq('full'),20,10)
    for n in COLS:
        raw[n] *= raw.lead_count/unit
    reference = raw.groupby(case).reference_mse.first()
    fields = raw.groupby(case)[list(COLS)].sum().join(reference).reset_index()
    per_file = fields.groupby(['medium','view','space','arm','file'])[[*COLS,'reference_mse']].mean()
    score = per_file.groupby(level=['medium','view','space','arm']).mean().reset_index()
    for k in COLS:
        score[k+'_pct'] = 100*score[k]/score.reference_mse
    return fields,score


def run():
    verify(AUDIT)
    score=checked(AUDIT,'signed_blocks.csv.gz')
    paired=equalize(score)
    window,sheet=total_gain(paired)
    DEST.mkdir(exist_ok=True)
    paired.to_csv(DEST/'matched_blocks.csv.gz',index=False,compression=GZIP)
    window.to_csv(DEST/'matched_windows.csv.gz',index=False,compression=GZIP)
    sheet.to_csv(DEST/'summary.csv',index=False)
    save_receipt(DEST,'receipt.json',code=sha_file(Path(__file__)),audit=sha_file(AUDIT/'receipt.json'),
                 diagnostic_equal_risk_uses_the_held_residual=True,new_native_denoises=0,new_confirmation_opened=0)
    columns=['medium','view','arm']+[k+'_pct' for k in COLS]
    print(sheet.query('space=="outside" and arm in ["native","observed_error","auxiliary_motion","damping"]')[columns]
          .round(6).to_string(index=False),flush=True)


if __name__=='__main__':
    run()
