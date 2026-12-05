# Fixed-forecast competitors and empirical arbitration

The original-source stack with eleven members reduced full-window physical MSE from 0.000123021 (BIV alone) to 0.000122720 on the source Re holdout. That is 0.245% across 15 files, with a paired file-bootstrap interval of −0.084% to +0.616%. Eleven of 15 files improved. Exact future-assisted selection of one of the eleven members per window reached 0.000121598, a 1.16% reduction from BIV. A signed or recurrent mechanism cannot be inferred from these combinations.

## Original-only measurements

All entries below are full 20-lead physical velocity MSE multiplied by 10⁶, averaged by original file. The old cohorts had already been used in research. These are cross-condition development results. The old controlled-cylinder group and the old cylinder group are separate.

| Used split | Files | BIV | Learned H | Inverse-error field | FFORMA11 | True-MSE stack11 | Rolling median11 | Dense11 + source perturbations | Frozen spectral history | Twelve-member window oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Source Re selection | 15 | 123.02 | 197.98 | 250.34 | 122.74 | 122.72 | 154.61 | 125.05 | 180.60 | 121.57 |
| First controlled cylinder | 10 | 903.43 | 973.29 | 1259.03 | 906.70 | 895.90 | 952.19 | 854.07 | 691.07 | 680.09 |
| First cylinder | 12 | 1597.71 | 1123.91 | 2176.17 | 1592.45 | 1566.69 | 1265.28 | 1195.82 | 941.37 | 904.23 |
| First FSI | 5 | 2655.50 | 387.62 | 237.92 | 2664.62 | 2550.66 | 412.86 | 629.84 | 224.58 | 219.65 |
| Old foil cohort | 19 | 563.64 | 18.09 | 18.05 | 570.55 | 532.07 | 30.09 | 28.55 | 15.30 | 14.98 |

The full five-phase registered set has 162 file entries, of which 160 survive the shared sequence-content filter. Files are treated as units, including their origins. The per-phase tables and paired intervals are retained in `combo_*_unique.csv`, `combo_*_registered.csv` and `combo_paired.csv.gz`. Full issued forecasts are reproducible from the locked caches and weights. Each window retains its 20 individual lead losses, within-window and mean-field error, first/early/late MSE, finite lag-1/lag-4 differences, fluctuation correlation/energy and signed inner products to both native and H.

The source file-equal constant simplex selected only BIV in the eleven-member bank. A source-supervised dense 3×3 field model with 1800 updates similarly approached pure BIV. With the adapt candidate's identical 35% perturbed issued-reference training distribution, its first FSI MSE fell from 2655.4 to 629.8 and old foil from 563.7 to 28.6. This identifies the weighting of observed wrong-reference examples as material to transfer. It still trailed the standalone measured inverse-error field and spectral X-only predictor on those groups. The original-space FFORMA/stack received the frozen spectral history itself as a twelfth candidate in an additional source fit. The twelve-member true-MSE stack reached 122.71 on source, 2508.13 on first FSI and 523.40 on old foil. Supplying a good expert did not ensure that original-source validation learned when to use it.

The thirty-two-round FFORMA6, ninety-six-round stack6 and the frozen learned H achieved 211.38, 200.56 and 197.98 on source. The winner among six individual forecasts selected using the actual target per window reached 248.00. Convex combinations can beat the best individual member on the same window. Source-selected rolling pseudo-observations did not give a general gain over fixed initial median weights. The entire individual-expert bank, measured prefix covariance simplexes and both median variants are included in the output CSVs; the synapse-inspired deterministic limit only tests the point-forecast arbitration idea.

## Information, numerics and evaluation budget

The six individually issued members are mean, persistence, temporal drift, level AR, increment AR and Fourier persistence with estimated AR1. The eleven-member bank appends native DiPred, direct-corrected DiPred, H, the empirical inverse-error field and BIV. The twelfth member is the exact orig seed-42 history-only spectral correction. The previous six can issue physical forecasts at observed cuts 10 and 12. Native, corrected and neural twenty-frame-only members have no measured prefix hindcast. Their rolling-median starting error is a per-member fit-only calibration against observed prefix RMS. One rolling median serves as subsequent pseudo-observation and no future measurement arrives. Independent source clips prevent overlap across model-fitting and checkpoint-selection Re groups. Stored fit sufficient statistics were checked against direct forecasts and a finite-difference gradient. See `combination_checks.json`.

The boosted comparators use every fitting window (899, 31 originals) and 64 equally sized component, lead and spatial blocks/window, file-equal. Both objectives have identical max_depth=3, η=.10, max_bin=32 and 96-round caps; selected (six, eleven) counts are (32,96) for FFORMA and (96,64) for stack. A late optimum is a budget boundary, not a convergence proof. The synchronous batch-one median sampling during shared-A100 load measured 18.4 ms for native+strong, 51.1 ms for H, 52.5 ms for empirical, 85.3 ms for FFORMA11 end-to-end and 87.2 ms for stack11. Median11 with forward updates took 115.0 ms including native. Raw timing retains interleaved order, cached and end-to-end issue modes. The empirical and six-only algorithms issue zero DiPred trajectories. Expanded candidates share one four-denoising issuance. The constant11 inference implementation computes the full bank; the selected source solution can be returned directly as BIV.

`COMBINATION_SOURCES.json` links both primary publications and the author-linked FFORMA repository with inspected revision. `combination_freeze.json` stores original artifacts frozen before reopening any old panel. `matched/freeze.json` stores the additional original-only 12-member comparison. Later added competitors have their own source-only training identity. All oracles are isolated in the evaluation script and are excluded from deployable model lists.

## Reproduction

From this folder:

```bash
source combine_env.sh
python combine_data.py
python combine_fit.py fforma
python combine_fit.py stack
python combine_fit.py constants
python combine_score.py source_selection confirm reserve foil settings paired
python combine_checks.py
python combine_audit.py original
python dense_combine.py orig stress
python multi_combine.py matched
python weighted_twelve.py matched
python extended_score.py matched source_selection confirm reserve foil settings paired
python combine_timing.py
```

`CombinationSuite().predict(x,b,v,arms=['fforma11','stack11','synapse11'])` returns batch physical forecasts of shape [B,2,20,32,64]. `Combination('stack6')(x)` performs a history-only issue. The twelve-member callable is `TwelfthCombination('stack12','matched')(x,b,v)` from `bank_twelve.py`. `DenseCombination('stress')(x,b,v)` and `WeightedTwelve('matched')(x,b,v)` serve the two extra dense learned competitors. The observed inputs supply every predictor; the ground-truth argument is confined to training and scoring.

## Counterexample to identifying a learned transfer rule on the original source

q beat the frozen spectral history S on 59 of 60 source-selection windows. In the five old content-unique cohorts q beat S on only 13 of 320 windows (6/54, 2/50, 0/38, 1/68 and 4/110 in chronological order). The group assignments here use observed targets solely for post hoc diagnosis. In the first old controlled-cylinder set, the original-source signed-anchor model on q-favorable windows improved S by 14.3% on four participating files. On q-unfavorable windows in the same geometry it worsened S by 33.1% on eight participating files. A file can contribute different windows to both cells, so these subgroup file counts must not be added. The model worsened S on every first-cohort cylinder and FSI file. This within-geometry split narrows the failure to inadequate identification of when the actually issued reference is helpful. Original-only source rewards agreeing with q almost everywhere. It does not demonstrate that gated transfer learned when to abstain.

The additional twelve-member dense convex head reads the same strong history, optimizes the anchored candidate's normalized MSE on batch 12 for 1800 updates and has 133,104 trainable parameters. On the original holdout it selected step 150, MSE 0.000123020, again close to BIV. A constant fit that assigns 93.9% to BIV and 6.1% to S reaches 0.000122722 on the original holdout, so mechanism claims require a separately trained history-only model, a strong fixed mixture and a held-out evaluation with genuine reference opportunity.

A second synchronized batch-one run includes the identical spectral-history member in all twelve-member outputs. Spectral history alone took 33.1 ms, 12-member MSE stacking took 50.5 ms, FFORMA took 51.5 ms and dense twelve-member stacking took 45.4 ms end-to-end. GPU sharing changed between timing suites, so compare rows within a suite. See `extended_matched_timing.csv`. The signed candidate and stored model's additional costs cannot be inferred from parameter count.

The original frozen signed-anchor audit projects its update onto the whole-window direction q−S. The source mean projected coefficient was 0.954; the target-assisted, clipped best coefficient averaged 0.866. The first controlled-cylinder, cylinder and FSI groups had learned coefficients 0.929, 0.940 and 0.684, compared with respective target-optimal coefficients 0.369, 0.172 and 0.000. Only 1.1%, 1.8% and 4.5% of update energy was orthogonal to q−S on those groups. Replacing q by S with the same weights gave −1.2%, +0.3% and −3.0% relative gain vs S. This intervention demonstrates dependence on q and quantifies its inappropriate direction on the FSI files. The feature-route ablations and matched refits remain necessary for attributing value specifically to signed support.
