"""Write a bounded, reproducible source conclusion from the final paired tables."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from risk_data import HERE,HOLDS


def fmt(x):
    return f'{x:.2f}'


def main():
    pairs=pd.read_csv(HERE/'paired.csv',dtype={'seed':str})
    def gain(model,ref,pop,seed='mean',scope='held_rotations',route='clean'):
        q=pairs[(pairs.model==model)&(pairs.ref==ref)&(pairs.population==pop)&(pairs.seed==seed)&
                (pairs.scope==scope)&(pairs.route==route)]
        assert len(q)==1
        r=q.iloc[0]
        return f'{r.gain:+.2f}% [{r.low:+.2f}, {r.high:+.2f}]'
    groups=pd.read_csv(HERE/'domain_scores.csv')
    hold=groups[groups.status=='held'].groupby(['domain','arm']).mse.mean().unstack()*1e6
    state=pd.read_csv(HERE/'included_and_held.csv')
    historical=pd.read_csv(HERE/'seen_calibrated_mix.csv')
    hmean=historical.groupby(['fold','mode']).mean(numeric_only=True)
    causal=pd.read_csv(HERE/'held_native_use.csv')
    native=causal.groupby(['domain','arm']).mean(numeric_only=True)
    lead=pd.read_csv(HERE/'lead_segments.csv')
    lead=lead[(lead.status=='held')&lead.arm.str.startswith('full')].groupby(['domain','arm','segment']).mse.mean().unstack()*1e6
    w=pd.read_csv(HERE/'risk_weights.csv')
    vs=['full_erm','full_robust','hist_erm','hist_robust','history_reference','native']
    ls=['# Group-weighted physical MSE and leave-family-out transfer','',
        f'Training the same seven-field neural readout with a smooth worst-group objective reduced the worst covered validation risk in the primary released-library comparison. On the three whole held-out source families, its three-seed aggregate physical-MSE gain against matched group-balanced ERM was **{gain("full_robust","full_erm","equal_family")}**. The held-family comparison uses 24 independent validation files. The three source families have prior project use; all held-family tests here apply to new refits. NTNU and MeshGraphNets were excluded.','',
        '## Held families','',
        'Three-seed mean physical MSE ×10⁶. Each model was trained independently, and risks were averaged across seeds without averaging predicted fields. The robust/ERM contrast holds the architecture, batches, training budget, fold training-history normalization, and validation selection criterion fixed.','',
        '| Destination held from training and selection | Full ERM | Full robust | X-only ERM | X-only robust | Historical reference H | Native | Robust versus ERM, file-paired 95% CI |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for g in HOLDS:
        vals=' | '.join(fmt(hold.loc[g,arm]) for arm in vs)
        ls.append(f'| {g} | {vals} | {gain("full_robust","full_erm",g)} |')
    ls+=['','Positive gain means lower physical MSE. Bootstrap resamples files within each destination, then recomputes the geometric mean of the three family risk ratios. The interval accounts for source-file sampling for these models, with seeds paired first. Shear, convection, and FSI have eight, ten, and six files respectively. They are disjoint families in this refitting protocol. The file counts and use history constrain extrapolation to other facilities.','',
         '| Endpoint being tested | Equal-family MSE gain |','|---|---:|']
    for seed in ['42','7','109']:
        ls.append(f'| Robust vs ERM, seed {seed} | {gain("full_robust","full_erm","equal_family",seed)} |')
    for a,b,n in [('hist_robust','hist_erm','Robust vs ERM with X only'),('full_erm','hist_erm','Native-derived information with ERM'),('full_robust','hist_robust','Native-derived information with robust training')]:
        ls.append(f'| {n}, three seeds | {gain(a,b,"equal_family")} |')
    ls+=['','The original seed did not pass the positive advancement criterion. Its held FSI X-only loss rose from 1409.6 to 1591.7 ×10⁻⁶. That 12.9% harm triggered the prespecified negative-tradeoff repeat. All three folds and all four heads were repeated at seeds 7 and 109 without changing the loss, architecture, source files, or selection rule.','',
         '## Did the objective actually change optimization?','',
         'The following normalized risks are divided by the realized MSE of the same historical reference H on each validation family. The three rotating rows report risk means across independent seed fits. The maximum column averages each fit’s worst covered family risk. The all-family rows use seed 42 and describe validation files from covered families.','',
         '| Fit and covered-family validation | ERM mean | Robust mean | ERM maximum | Robust maximum |','|---|---:|---:|---:|---:|']
    for fam,fold in [('issued','all'),('clean','all')]+[('clean',g) for g in HOLDS]:
        z=state[(state.route==fam)&(state.fold==fold)&(state.status=='seen')].groupby('arm')[['mean','max']].mean()
        ls.append(f"| {fam}, {fold} | {z.loc['full_erm','mean']:.4f} | {z.loc['full_robust','mean']:.4f} | {z.loc['full_erm','max']:.4f} | {z.loc['full_robust','max']:.4f} |")
    ls+=['','With the released seven-field library, the normalized mean and maximum were 0.6387 / 0.9210 for a matched 900-step refit of the previous population/FFORMA6 objective. The actual published 1200-step affine scored 0.6385 / 0.9167. For full robust versus the matched legacy full head, the in-family physical aggregate was '+gain('full_robust','full_legacy','equal_family','42','in_family','issued')+'. Robust weights concentrated on convection (0.30) and numerical foil (0.26), versus 0.05 on both plain numerical cylinder and FSI during the final selected block. On the full released head the effective number of groups was 4.62 out of seven. Raw batch weights, gradients, losses and selection curves are retained.','',
         '## What happens to the native contribution?','',
         'For each matched full model, the native dependence sums the two clean-library coefficients on frozen b and on the original direct forecast v. Signed affine weights can cancel; the mean absolute per-location sum below measures use of those combined fields. Masking replaces both with the source-fitted H and recomputes the same readout. Matched X-only refits remain the primary capacity control.','',
         '| Held destination | ERM absolute weight | Robust absolute weight | ERM gain vs recomputed mask | Robust gain vs recomputed mask | ERM full vs X-only | Robust full vs X-only |','|---|---:|---:|---:|---:|---:|---:|']
    for g in HOLDS:
        a,b=native.loc[(g,'full_erm')],native.loc[(g,'full_robust')]
        ls.append(f'| {g} | {a.abs_native_weight:.3f} | {b.abs_native_weight:.3f} | {a.gain_with_vs_masked:+.2f}% | {b.gain_with_vs_masked:+.2f}% | {gain("full_erm","hist_erm",g)} | {gain("full_robust","hist_robust",g)} |')
    ls+=['','For the frozen full/history pair, an additional source-only diagnostic fitted one global coefficient α on the covered validation families to predict Hmatched + α(Ffull−Hmatched). The destination quantities below are retrospective. A coefficient of one uses the full head; zero uses its separately trained X-only head. A different optimal destination coefficient can arise from changes to either member of the pair.','',
         '| Held family and training | α from covered families | Ideal destination-wide α | Full MSE | Same covered α, destination MSE | Ideal destination α, MSE | Per-window hindsight MSE |','|---|---:|---:|---:|---:|---:|---:|']
    for g in HOLDS:
        for mode in ['erm','robust']:
            z=hmean.loc[g,mode]
            ls.append(f'| {g}, {mode} | {z.alpha_seen:.2f} | {z.alpha_destination_oracle:.2f} | {z.full_mse*1e6:.1f} | {z.seen_global*1e6:.1f} | {z.hindsight_group*1e6:.1f} | {z.hindsight_window*1e6:.1f} |')
    ls+=['','The oracle uses destination truth only to diagnose available headroom. The deployed prediction uses only the frozen head. In particular, a static adjustment to training family weights has no sample-level estimate of when to trust the native-derived pair after a family shift. The apparent value of a native branch can also rise when the matched X-only model deteriorates. Comparing absolute error, same-weight interventions and the matched refit prevents that effect from being counted as progress.','',
         '## Lead dependence','',
         'Three-seed mean physical MSE ×10⁶ over actual output frames. The six 5:2 charts include all 20 measured points for each seed-42 rotation and the same per-lead native reference.','',
         '| Held family | ERM first | Robust first | ERM first five | Robust first five | ERM last five | Robust last five |','|---|---:|---:|---:|---:|---:|---:|']
    for g in HOLDS:
        ls.append('| '+g+' | '+' | '.join(f'{lead.loc[(g,a),s]:.1f}' for s in ['first','early5','late5'] for a in ['full_erm','full_robust'])+' |')
    ls+=['','## Information and deployment','',
         'Every tested readout is the existing 19,854-parameter spatial affine CNN. Group names enter the fitting loss aggregation and source selection only. The leading all-source experiment uses the released library. Because several of those auxiliary predictors were trained on numerical FSI, strict rotations replace them with five analytic history forecasts and the frozen b,v pair from the original DiPred/wake stack. The X-only head reads six physical history extrapolations and a repeated observed mean. No held-family labels enter the strict readout weights or historical reference. Membership of the original frozen backbone pretraining set is only known to the extent documented in its upstream lineage.','',
         'Within each fold one source-only constrained least-squares fit learns six convex coefficients on actual training Y to produce H. Both objectives use the same fixed group scale given by the true training MSE of H. A deterministic file-balanced sampler issues exactly the same windows to paired models. ERM uses uniform family weights, while the robust update uses 20% uniform and 80% softmax of the running per-group excess risk, with inverse temperature 4 and an exponential moving average over past batches. The full field is supervised only by measured future velocities. The EMA approximates a smooth worst-group training gradient. Prior-group risk and source labels are never available to the issued network.','',
         'Each head completed 900 optimizer updates. The 46 trained heads used 41,400 updates and 514,800 sample presentations. This includes four heads for each of three rotations at each of three seeds, plus ten covered-family controls. Every split saved 901 raw training rows with seven validation checkpoints, weight and batch-order digests, and file-level/per-frame source data. Some models selected the last available step. This experiment bounds the stated risk aggregation at a finite budget.','',
         'Use `RiskIssue(tag).from_fields(x,b,v)` with physical [B,2,20,32,64] fields, or issue directly with `RiskIssue(tag)(x)`. Live audits saw labels 99, 66, 33, 0 on the full predictors and zero native calls for the independently trained X-only models. The released-library ERM/robust head-only medians were 0.79/0.78 ms; complete batch-one calls were 197/194 ms on the same shared A100. Training aggregation did not change the inference graph. `bash reproduce.sh verify` checks the frozen evidence, while `bash reproduce.sh retrain` runs in a separate temporary directory. `paired.csv`, `covered_group_tradeoff.csv`, `held_native_use.csv`, `seen_calibrated_mix.csv` and `upstream.json` contain the supporting measurements and identifiers.']
    (HERE/'RESULTS.md').write_text('\n'.join(ls)+'\n')


if __name__=='__main__':
    main()
