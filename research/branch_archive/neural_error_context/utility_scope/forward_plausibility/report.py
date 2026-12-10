"""Generate the source-only result tables from frozen raw files and measured paired intervals."""
import json
import numpy as np
import pandas as pd
from plaus_data import HERE,TRAIN,VAL
from summarize_plaus import reduce


def main():
    scores=pd.read_csv(HERE/'scores.csv').set_index('arm')
    pairs=pd.read_csv(HERE/'paired.csv')
    rank=pd.read_csv(HERE/'ranking_by_source.csv')
    power=reduce(pd.read_csv(HERE/'power_only.csv.gz'),['center','exact_power','matched_time','rolled_time'],[]).assign(critic='power-only')
    rank=pd.concat((rank,power)).set_index(['critic','role'])
    role_names={'source_selection':'Original','sim_validation':'Numerical','valid':'Expanded'}
    def cmp(k,ref,role='criterion'):
        q=pairs[(pairs.arm==k)&(pairs.ref==ref)&(pairs.role==role)].iloc[0]
        return f'{q.gain:+.3f}% [{q.low:+.3f}, {q.high:+.3f}]'
    lines=['# Forward-path plausibility as a physical correction direction','',
        'The power-matched critic ranked the actual future above the predicted center on 97–100% of held source examples after domain/file weighting. Following its derivative with a separately trained, legal coefficient gave **'+cmp('mixed','center')+'** on the registered full-20-frame source score. Local ranking around the center produced **'+cmp('local','center')+'** versus the center but **'+cmp('local','temporal')+'** versus the direction from its ordinary temporal differences. Neither energy-gradient model beat the matched direct controls. Archive this point-prediction route at the screened budget.','',
        '## Comparison on real future fields','',
        'Physical MSE ×10⁶ over 20 frames. Equal original-file weights are used within each domain, and each source population averages its domains. The selection score divides each domain risk by its FFORMA6 risk, averages inside each population and takes the geometric mean across populations. Lower is better. File-clustered intervals use 5000 paired resamples.','',
        '| Issued prediction | Original | Numerical | Expanded | Source score |','|---|---:|---:|---:|---:|']
    names=[('native','Frozen native'),('center','Frozen seven-field affine center'),('mixed','Hard-negative score gradient'),('raw','Actual-negative-only score gradient'),
           ('mixed_precondition','Hard-negative gradient, observed-variance metric'),('local','Local paired score gradient'),
           ('local_precondition','Local paired gradient, observed-variance metric'),('direct_plain','Same-trunk direct MSE head, ordinary output'),
           ('direct','Same-trunk direct direction + matched coefficient'),('temporal','Temporal first difference + coefficient'),
           ('temporal_confidence','Temporal difference + critic confidence'),('amplitude','Amplitude direction alone'),('confidence','Amplitude direction + score and unsigned gradient magnitude'),
           ('direct_42_900','Previously released same-center direct, 900 updates'),('spatial_none_42_1200','Previously released spatial direct without observer, 1200 updates')]
    for tag,name in names:
        r=scores.loc[tag]
        lines.append(f"| {name} | {r.source_selection*1e6:.2f} | {r.sim_validation*1e6:.2f} | {r.valid*1e6:.2f} | {r.criterion:.6f} |")
    lines+=['','| Gradient model versus comparator | Full-score MSE improvement [95% interval] |','|---|---:|']
    for a,b,desc in [('mixed','direct_plain','Hard-negative vs ordinary direct'),('mixed','direct','Hard-negative vs calibrated direct direction'),
         ('mixed','temporal','Hard-negative vs temporal difference'),('mixed','confidence','Hard-negative vs confidence-only amplitude'),
         ('local','direct_plain','Local paired vs ordinary direct'),('local','direct','Local paired vs calibrated direct direction'),
         ('local_precondition','center','Variance-scaled local vs affine center'),('local','direct_42_900','Local paired vs published direct, 900 updates')]:
        lines.append(f'| {desc} | {cmp(a,b)} |')
    leads=pd.read_csv(HERE/'physical_leads.csv.gz')
    frames={'First frame':leads.lead.eq(1),'First five':leads.lead.le(5),'Last five':leads.lead.ge(16)}
    summaries={key:reduce(leads.loc[mask],['mse'],['arm']).set_index(['role','arm']).mse for key,mask in frames.items()}
    lines+=['','First-frame, early- and late-window physical MSE ×10⁶ use the same domain and file weights as the full-window calculation.','',
            '| Population and model | First frame | First five | Last five |','|---|---:|---:|---:|']
    for role,n in role_names.items():
        for tag in ['center','mixed','local','direct_plain','temporal']:
            lines.append('| '+n+', '+tag+' | '+' | '.join(f'{summary.loc[role,tag]*1e6:.2f}' for summary in summaries.values())+' |')
    lines+=['','## Why classification and correction diverge','',
        'The critic receives the actual measured X, the seven previously issued forecasts and a candidate future. It outputs a scalar logit; higher means more plausible. The physical update uses a single derivative of that score with respect to the candidate future at the frozen center. Negative training examples include actual issued fields, a candidate carrying the true series’ per-pixel temporal Fourier amplitudes and the center’s phases, and a real future at the wrong time selected from the same domain by observed activity. True-path circular shifts preserve temporal power. Exact power was verified to a relative FFT error of 5.33 ×10⁻⁸ in the independent numerical audit. The power-only baseline is an eight-feature linear ranker fitted exclusively on temporal spectral band power on the same direction-training files.','',
        '| Ranker and source | True above center | True above exact-power path | True above other matched real path | True above cyclic shift |','|---|---:|---:|---:|---:|']
    for role,n in role_names.items():
        for method in ('power-only','raw','mixed','local'):
            r=rank.loc[(method,role)]
            lines.append('| '+method+' / '+n+' | '+' | '.join(f'{100*r[k]:.1f}%' for k in ('center','exact_power','matched_time','rolled_time'))+' |')
    lines+=['','The power-only comparator can separate many real and issued paths and falls to chance under matched power. Hard-negative training recovers that ranking. Other physical differences and artifacts in phase-transplanted paths are possible, so this comparison only rules out the measured per-pixel temporal amplitude spectrum as a complete explanation. Wrong-time targets can be physically plausible in stationary conditions.','',
         'The columns below compare the raw score gradient to the *true remaining error after the frozen affine center*. The quiet spatial quartile uses one threshold per sample computed across the observed component and pixel activities. High temporal frequencies comprise real-FFT bins k ≥ 5 of the 20-frame signal, with correct two-sided power accounting.','',
         '| Source and direction | Raw physical cosine | Gradient energy in quiet quartile | Actual error energy there | High-frequency gradient fraction | High-frequency error fraction |',
         '|---|---:|---:|---:|---:|---:|']
    geom=pd.read_csv(HERE/'gradient_by_source.csv').set_index(['role','critic','metric'])
    for role,n in role_names.items():
        for method,metric in [('mixed','raw_physical'),('mixed','variance_scaled'),('local','raw_physical')]:
            r=geom.loc[role,method,metric]
            lines.append(f'| {n}, {method} {metric} | {r.cosine:.3f} | {r.quiet_fraction:.1%} | {r.error_quiet_fraction:.1%} | {r.highfreq_fraction:.1%} | {r.error_highfreq_fraction:.1%} |')
    lines+=['','Multiplying by the observed local variance removes much of the concentration in quiet pixels, but the legal field result stays near the center. The matched direct direction and the temporal difference provide strong opportunity controls for target-informed coefficient fitting.','',
      '| Source and direction | Target-informed per-issue scalar gain | Target-informed signed tile gain | Target-informed positive-only tile gain |','|---|---:|---:|---:|']
    oracle=pd.read_csv(HERE/'oracle_by_source.csv').set_index(['role','arm'])
    for role,n in role_names.items():
        for k in ['mixed','local','direct','temporal']:
            q=oracle.loc[role,k];ls=[100*(1-q[v]/q.mse) for v in ('global_oracle','tile_oracle','positive_tile_oracle')]
            lines.append('| '+n+', '+k+' | '+' | '.join(f'{v:.2f}%' for v in ls)+' |')
    lines+=['','The oracle table projects the held target onto the same legal candidate direction after tile RMS normalization. A single retrospective scalar and 320 independently fitted component/tile/lead coefficients are different ceilings. None is used for model or coefficient selection. All directions, including the ordinary temporal difference, benefit from target access. The large per-tile ceiling shows available field freedom, not a deployed solution.','',
        '## Final localized test','',
        'The global ranking loss need not order small displacements near the issued center. A final refit kept the architecture, four score evaluations per training sample and 600-update budget. It used symmetric perturbations of the center and actual target MSE to define the closer side of each tile. An auxiliary 15% preserved power-matched ranking. The scalar used at issue is still the mean of the original two-channel score map. The tests below use fresh source-validation directions. The probe containing Y−center is explicitly privileged and only used for diagnosis.','',
        '| Held source | Accuracy on true-residual probe | Accuracy on issued band disagreement | Accuracy on temporal difference | Accuracy on wrong-time probe |','|---|---:|---:|---:|---:|']
    lc=reduce(pd.read_csv(HERE/'local_sign_test.csv.gz'),['accuracy'],['probe']).pivot(index='role',columns='probe',values='accuracy')
    for role,n in role_names.items():
        lines.append('| '+n+' | '+' | '.join(f'{lc.loc[role,k]:.1%}' for k in ('target_direction','band_direction','time_difference','wrong_time'))+' |')
    lines+=['','Increasing local ranking accuracy still left the physical point forecast behind the simple alternatives. The relevant bottleneck is the direction and magnitude of the forecast correction on independently held sources; separating realized trajectories from imperfect forecasts is considerably easier in this setting. These results cover one seed and a bounded critic family. They do not rule out another conditional energy, noise model or generative prior.','',
       '## Data, supervision and runtime','',
       '| Population | Direction fitting files / windows | Independent coefficient files / windows | Held files / windows |','|---|---:|---:|---:|']
    ds=json.loads((HERE/'source_split.json').read_text())
    for t,v,n in zip(TRAIN,VAL,['Original','Numerical','Expanded']):
        ids=[ds['direction/'+t],ds['calibration/'+t],ds['validation/'+v]]
        lines.append('| '+n+' | '+' | '.join(f"{len(z['files'])} / {z['windows']}" for z in ids)+' |')
    costs=pd.read_csv(HERE/'timing.csv').groupby(['arm','mode']).ms.median().unstack()
    flags=json.loads((HERE/'numeric.json').read_text())
    lines+=['','The trained affine center is common to all predictions and comes from earlier source training and selection. The direction and coefficient heads use separate original files in this study. The source validation files have prior development use; this study made no new external-data reads. Every actual update uses measured future Y for supervision only. Neither historical predictions nor a teacher field serve as labels. Direction and coefficient heads consume the same input fields and fixed source splits. The ordinary direct head has the same 23,574 parameters, trunk and 600 optimization steps as each critic. Each of ten 409-parameter coefficient heads receives 300 updates; all initial errors and sample draws are matched within each stage. The shared coefficient architecture bounds this screen and can itself underfit. Gradient models require a single backward pass through the critic. Legal correction signs may differ by component, 8×8 tile and four-frame lead group.','',
       '| Model | Median correction-only ms | Median whole-issue ms |','|---|---:|---:|']
    for k,r in costs.iterrows():lines.append(f'| {k} | {r["head"]:.2f} | {r.whole:.2f} |')
    lines+=['',f'Timings use five interleaved batch-one trials on the shared A100. Every audited full model took a single frozen native trajectory with four original labels, 99, 66, 33 and 0. The finite-difference error for the physical VJP was {flags["relative_direction_error"]:.6f} relative. Reusing an existing x,b,v triplet makes zero additional native calls. The standalone and cached interfaces are in `issue_plaus.py`. `reproduce.sh verify` checks the release and `reproduce.sh retrain` writes a separate temporary run. The package includes all 20 frame measurements, lag and fluctuation metrics, per-file confidence intervals, raw training losses, coefficient signs, negative controls and the 5:2 measured curves.']
    (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':main()
