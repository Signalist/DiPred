# Group-weighted physical MSE and leave-family-out transfer

Training the same seven-field neural readout with a smooth worst-group objective reduced the worst covered validation risk in the primary released-library comparison. On the three whole held-out source families, its three-seed aggregate physical-MSE gain against matched group-balanced ERM was **-1.43% [-2.80, -0.45]**. The held-family comparison uses 24 independent validation files. The three source families have prior project use; all held-family tests here apply to new refits. NTNU and MeshGraphNets were excluded.

## Held families

Three-seed mean physical MSE ×10⁶. Each model was trained independently, and risks were averaged across seeds without averaging predicted fields. The robust/ERM contrast holds the architecture, batches, training budget, fold training-history normalization, and validation selection criterion fixed.

| Destination held from training and selection | Full ERM | Full robust | X-only ERM | X-only robust | Historical reference H | Native | Robust versus ERM, file-paired 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|
| shear_flow | 2077.26 | 2096.34 | 2006.28 | 1998.41 | 1980.14 | 6329.62 | -0.92% [-4.94, +1.65] |
| rayleigh_benard | 17868.18 | 17794.79 | 18742.78 | 18552.55 | 18422.08 | 21467.76 | +0.41% [-0.26, +1.62] |
| numerical_fsi | 1232.55 | 1279.87 | 1292.02 | 1474.50 | 1849.11 | 3574.96 | -3.84% [-4.16, -3.26] |

Positive gain means lower physical MSE. Bootstrap resamples files within each destination, then recomputes the geometric mean of the three family risk ratios. The interval accounts for source-file sampling for these models, with seeds paired first. Shear, convection, and FSI have eight, ten, and six files respectively. They are disjoint families in this refitting protocol. The file counts and use history constrain extrapolation to other facilities.

| Endpoint being tested | Equal-family MSE gain |
|---|---:|
| Robust vs ERM, seed 42 | -0.88% [-1.78, +0.37] |
| Robust vs ERM, seed 7 | +0.40% [-3.80, +2.06] |
| Robust vs ERM, seed 109 | -3.93% [-4.74, -2.30] |
| Robust vs ERM with X only, three seeds | -4.01% [-4.68, -2.67] |
| Native-derived information with ERM, three seeds | +1.98% [-11.55, +3.97] |
| Native-derived information with robust training, three seeds | +4.41% [-10.04, +6.69] |

The original seed did not pass the positive advancement criterion. Its held FSI X-only loss rose from 1409.6 to 1591.7 ×10⁻⁶. That 12.9% harm triggered the prespecified negative-tradeoff repeat. All three folds and all four heads were repeated at seeds 7 and 109 without changing the loss, architecture, source files, or selection rule.

## Did the objective actually change optimization?

The following normalized risks are divided by the realized MSE of the same historical reference H on each validation family. The three rotating rows report risk means across independent seed fits. The maximum column averages each fit’s worst covered family risk. The all-family rows use seed 42 and describe validation files from covered families.

| Fit and covered-family validation | ERM mean | Robust mean | ERM maximum | Robust maximum |
|---|---:|---:|---:|---:|
| issued, all | 0.6348 | 0.6400 | 0.9236 | 0.9050 |
| clean, all | 0.7569 | 0.7703 | 0.9587 | 0.9383 |
| clean, shear_flow | 0.7143 | 0.7303 | 0.9553 | 0.9267 |
| clean, rayleigh_benard | 0.7258 | 0.7431 | 0.9574 | 0.9369 |
| clean, numerical_fsi | 0.8088 | 0.8244 | 0.9838 | 0.9647 |

With the released seven-field library, the normalized mean and maximum were 0.6387 / 0.9210 for a matched 900-step refit of the previous population/FFORMA6 objective. The actual published 1200-step affine scored 0.6385 / 0.9167. For full robust versus the matched legacy full head, the in-family physical aggregate was -0.92% [-1.56, -0.20]. Robust weights concentrated on convection (0.30) and numerical foil (0.26), versus 0.05 on both plain numerical cylinder and FSI during the final selected block. On the full released head the effective number of groups was 4.62 out of seven. Raw batch weights, gradients, losses and selection curves are retained.

## What happens to the native contribution?

For each matched full model, the native dependence sums the two clean-library coefficients on frozen b and on the original direct forecast v. Signed affine weights can cancel; the mean absolute per-location sum below measures use of those combined fields. Masking replaces both with the source-fitted H and recomputes the same readout. Matched X-only refits remain the primary capacity control.

| Held destination | ERM absolute weight | Robust absolute weight | ERM gain vs recomputed mask | Robust gain vs recomputed mask | ERM full vs X-only | Robust full vs X-only |
|---|---:|---:|---:|---:|---:|---:|
| shear_flow | 0.180 | 0.165 | -1.49% | -2.36% | -3.54% [-52.41, +2.06] | -4.90% [-59.45, +1.76] |
| rayleigh_benard | 0.253 | 0.220 | +11.83% | +11.29% | +4.67% [+3.76, +5.51] | +4.08% [+3.21, +4.87] |
| numerical_fsi | 0.305 | 0.257 | +0.33% | -0.60% | +4.60% [+2.37, +6.03] | +13.20% [+11.07, +15.09] |

For the frozen full/history pair, an additional source-only diagnostic fitted one global coefficient α on the covered validation families to predict Hmatched + α(Ffull−Hmatched). The destination quantities below are retrospective. A coefficient of one uses the full head; zero uses its separately trained X-only head. A different optimal destination coefficient can arise from changes to either member of the pair.

| Held family and training | α from covered families | Ideal destination-wide α | Full MSE | Same covered α, destination MSE | Ideal destination α, MSE | Per-window hindsight MSE |
|---|---:|---:|---:|---:|---:|---:|
| shear_flow, erm | 0.85 | 0.42 | 2077.3 | 2030.1 | 1959.6 | 1892.7 |
| shear_flow, robust | 0.87 | 0.32 | 2096.3 | 2052.8 | 1970.2 | 1902.5 |
| rayleigh_benard, erm | 0.82 | 0.85 | 17868.2 | 17849.8 | 17837.6 | 17661.1 |
| rayleigh_benard, robust | 0.85 | 0.86 | 17794.8 | 17771.2 | 17770.6 | 17615.7 |
| numerical_fsi, erm | 0.86 | 0.58 | 1232.5 | 1196.0 | 1163.1 | 1149.2 |
| numerical_fsi, robust | 0.92 | 0.78 | 1279.9 | 1276.4 | 1263.3 | 1250.5 |

The oracle uses destination truth only to diagnose available headroom. The deployed prediction uses only the frozen head. In particular, a static adjustment to training family weights has no sample-level estimate of when to trust the native-derived pair after a family shift. The apparent value of a native branch can also rise when the matched X-only model deteriorates. Comparing absolute error, same-weight interventions and the matched refit prevents that effect from being counted as progress.

## Lead dependence

Three-seed mean physical MSE ×10⁶ over actual output frames. The six 5:2 charts include all 20 measured points for each seed-42 rotation and the same per-lead native reference.

| Held family | ERM first | Robust first | ERM first five | Robust first five | ERM last five | Robust last five |
|---|---:|---:|---:|---:|---:|---:|
| shear_flow | 43.9 | 48.9 | 306.9 | 305.7 | 2829.3 | 2860.7 |
| rayleigh_benard | 2838.8 | 2835.9 | 8089.4 | 8100.6 | 24716.8 | 24417.6 |
| numerical_fsi | 27.2 | 26.1 | 126.6 | 120.3 | 2634.2 | 2777.2 |

## Information and deployment

Every tested readout is the existing 19,854-parameter spatial affine CNN. Group names enter the fitting loss aggregation and source selection only. The leading all-source experiment uses the released library. Because several of those auxiliary predictors were trained on numerical FSI, strict rotations replace them with five analytic history forecasts and the frozen b,v pair from the original DiPred/wake stack. The X-only head reads six physical history extrapolations and a repeated observed mean. No held-family labels enter the strict readout weights or historical reference. Membership of the original frozen backbone pretraining set is only known to the extent documented in its upstream lineage.

Within each fold one source-only constrained least-squares fit learns six convex coefficients on actual training Y to produce H. Both objectives use the same fixed group scale given by the true training MSE of H. A deterministic file-balanced sampler issues exactly the same windows to paired models. ERM uses uniform family weights, while the robust update uses 20% uniform and 80% softmax of the running per-group excess risk, with inverse temperature 4 and an exponential moving average over past batches. The full field is supervised only by measured future velocities. The EMA approximates a smooth worst-group training gradient. Prior-group risk and source labels are never available to the issued network.

Each head completed 900 optimizer updates. The 46 trained heads used 41,400 updates and 514,800 sample presentations. This includes four heads for each of three rotations at each of three seeds, plus ten covered-family controls. Every split saved 901 raw training rows with seven validation checkpoints, weight and batch-order digests, and file-level/per-frame source data. Some models selected the last available step. This experiment bounds the stated risk aggregation at a finite budget.

Use `RiskIssue(tag).from_fields(x,b,v)` with physical [B,2,20,32,64] fields, or issue directly with `RiskIssue(tag)(x)`. Live audits saw labels 99, 66, 33, 0 on the full predictors and zero native calls for the independently trained X-only models. The released-library ERM/robust head-only medians were 0.79/0.78 ms; complete batch-one calls were 197/194 ms on the same shared A100. Training aggregation did not change the inference graph. `bash reproduce.sh verify` checks the frozen evidence, while `bash reproduce.sh retrain` runs in a separate temporary directory. `paired.csv`, `covered_group_tradeoff.csv`, `held_native_use.csv`, `seen_calibrated_mix.csv` and `upstream.json` contain the supporting measurements and identifiers.
