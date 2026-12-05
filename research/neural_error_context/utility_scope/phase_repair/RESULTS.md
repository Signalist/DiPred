# Spatial displacement and temporal reparameterization of a frozen 20-frame forecast

The learned local clock reduced prediction error against an independently trained, exactly parameter-matched direct field head at all three seeds. The mean gain on the registered three-population criterion was **0.58%** (paired source-file 95% interval 0.12% to 1.38%). Replacing the clock with a trainable sign-insensitive temporal smoother explained most of the initial single-seed gain. The local clock had an original-frame penalty and did not reliably improve on the existing strong spatial heads. Spatial displacement showed a clearer advantage on the numerical geometries than on expanded shear and convection. Only source data were read in this study.

## What the model learns

The frozen source-trained spatial affine model combines seven predictions derived from the observed 20 frames and the single native forecast. A 28,660-parameter CNN receives these predictions, the observed velocities, their time changes and the frozen affine field. Its two unrestricted additive output channels are available to every model. Two additional channels generate state changes per frame, integrated over the forecast and smoothly bounded to ±5 units. All branches start at exactly zero; every full model initially reproduces the same affine center.

- **Space.** The two coordinates specify one horizontal and one vertical displacement per pixel per forecast time. Bilinear interpolation moves the predicted center's departure from the observed time mean with replicated spatial boundaries. The previously tested four-region wake displacement, transport of historical frames as features, and linear spatial derivative stencils act on different fields or have different spatial degrees of freedom. The comparison and paths are in `PROTOCOL.md`.
- **Time.** Each physical velocity component gets a bounded, spatially local clock. Its advance always remains positive since the maximum change of displacement per frame is 0.65. The operator interpolates the issued center along time, using the last observed field at time zero and the final issued field beyond time 20. The same time shift applies to all information forming that center. The two component clocks can differ. This is an explicit structural assumption.
- **Direct control.** Two identically accumulated, equally parameterized local channels add a physical velocity residual scaled by observed component variability. This control has the same input, local trunk, spatial context, temporal receptive field and additional unrestricted additive head.
- **History controls.** Independently trained all-X variants take the observed-data FFORMA6, empirical, temporal anchor and X-only forecasts and the source-trained historical affine center. A live test altered all native-derived slots and the supplied b,v without changing the output. Full candidates reuse a single native issue with four denoising stages.

The B slot in the released prediction library is the **band-corrected B**. The native benchmark and ordinary shadow baseline here both use the actual uncorrected b from the original issue stream. Raw model logs carry `band` separately from `native_leads.csv.gz`.

## Uniform source evaluation

Physical MSE ×10⁶. Each domain has equal file weights. Each population takes its domain average. For the selection score, divide each domain MSE by FFORMA6 MSE, take equal domain means inside each population, then the geometric mean across the three populations. This treats differently scaled source classes comparably. The three-seed rows average per-file risks across separately issued models, without ensembling their outputs.

| Method | Original | Numerical | Expanded | Selection score ↓ |
|---|---:|---:|---:|---:|
| Native DiPred | 130.54 | 4294.20 | 13898.69 | 1.41538 |
| FFORMA6 | 218.84 | 2487.15 | 10520.11 | 1.00000 |
| Frozen expanded affine | 125.73 | 1496.35 | 9308.80 | .67233 |
| Existing expanded direct, 1200 steps | 128.82 | 1542.21 | 9305.99 | .68110 |
| Existing spatial direct, no observer, 1200 steps | 125.94 | 1493.66 | 9060.17 | .65928 |
| Existing spatial drift, 1200 steps | 126.25 | 1490.54 | 9036.43 | .65811 |
| Existing spatial signed, 1200 steps | 126.01 | 1492.74 | 8911.47 | .65682 |
| Existing strong-history ordinary shadow | 138.59 | 1328.79 | 11132.57 | .70919 |
| Direct control, 900, seed 42 | 126.20 | 1502.78 | 9043.52 | .66404 |
| Spatial warp, 900, seed 42 | 126.09 | 1478.20 | 9177.36 | .66573 |
| Local clock, 900, seed 42 | 126.15 | 1486.21 | 8977.96 | .65634 |
| X-only clock, 900, seed 42 | 173.26 | 1597.58 | 9139.60 | .74374 |
| Global clock retrain, 900, seed 42 | 126.25 | 1486.46 | 8974.84 | .65906 |
| Symmetric temporal smoothing retrain, 900, seed 42 | 126.01 | 1491.31 | 8978.23 | .65809 |
| Direct, 900, three-seed mean risk | 126.09 | 1500.41 | 9073.41 | .66299 |
| Spatial warp, 900, three-seed mean risk | 126.09 | 1479.55 | 9196.66 | .66666 |
| Local clock, 900, three-seed mean risk | 126.14 | 1487.09 | 9015.29 | .65916 |
| Direct, 1800, seed 42 | 126.22 | 1492.39 | 8967.72 | .65297 |
| Spatial warp, 1800, seed 42 | 126.19 | 1471.37 | 9041.99 | .65700 |
| Local clock, 1800, seed 42 | 126.00 | 1476.04 | 8842.52 | .64794 |

Original train/select had 899/60 windows, numerical 1104/240 and expanded 196/72. The 372 validation windows cluster into 63 original files in seven domains across three source populations. Each update drew four windows per source with uniform domain and file weights. Each sample's all-20-frame physical MSE was normalized by the corresponding fixed training-domain FFORMA6 risk. Source selection used the registered metric every 150 steps. The archive contains each raw curve, selected checkpoint, all 20 physical lead values for every issue, full per-file comparisons and 5000-replicate file-clustered intervals. Intervals reflect this validation cohort; these source files have served in model development.

## What survives counterfactuals

Versus its matched direct refit, the clock's 900-update score improvements at seeds 42, 7 and 109 were 1.16%, 0.30% and 0.27%. In the per-file three-seed analysis, original-source physical gain was −0.04% [−0.21, 0.19], numerical +0.89% [0.63, 1.14], and expanded +0.64% [0.18, 1.13]. The seed-42 1800-step gain was +0.77% [0.40, 1.02]. Both long-budget models were selected at the endpoint, so further convergence is unknown.

Against the previously trained 1200-step observer-free spatial head, the 900-step clock's three-seed gain was +0.02% [−0.16, 0.26]; against the prior signed spatial head it was −0.36% [−0.68, −0.09]. These cross-architecture references have different parameterization and budget. A larger direct training budget also markedly improves the direct control. The registered ≥1% screen was met by the initial seed, while the pooled source estimate falls below it.

On the same clock weights, reversing the clock cost 1.00% [0.75, 1.26] and removing it cost 0.36% [0.24, 0.52]. Averaging the clock spatially cost only 0.02% [−0.10, 0.09]. Independently retraining a global clock left a 0.41% gain for the local clock [0.05, 0.90]. Retraining a symmetric, sign-insensitive temporal smoother reduced that margin to 0.27% [−0.07, 0.57]. All these comparisons use the registered three-population score. The data support a small advantage of interpolation over the matched fully additive architecture. They leave the independent contribution of locally signed time shifts unresolved. They also exhibit a native dependence: the full-model source score exceeded the independently refitted history-only clock by 11.75% [8.42, 13.52].

The symmetrical interpolation kernel originally evaluated both directions through an integer-knot interpolation derivative that made its initial direction gradient zero. The gradient audit stopped this invalid run after one optimizer update. The corrected, algebraically equivalent magnitude interpolation evaluates the right-sided curvature at zero; its fitted output agreed with the symmetric physical expression to 2.98 ×10⁻⁸ on a source issue. The failed gradient audit and corrected training log are retained.

## Lead-dependent trade-off

Seed 42, 900 updates, physical MSE ×10⁶. The time model improved all three late-window averages while worsening all three first frames; no frame was gated or replaced after training.

| Model and population | Frame 1 | Frames 1–5 | Frames 16–20 |
|---|---:|---:|---:|
| Direct, original | 13.16 | 54.35 | 179.02 |
| Local clock, original | 13.64 | 54.66 | 178.36 |
| Direct, numerical | 130.51 | 546.24 | 2274.62 |
| Local clock, numerical | 137.46 | 548.78 | 2237.94 |
| Direct, expanded | 1342.98 | 3878.61 | 12367.38 |
| Local clock, expanded | 1422.21 | 3854.56 | 12242.90 |

Numerical dynamic MSE decreased from 1073 to 1062 ×10⁻⁶ and fluctuation correlation rose from .734 to .737. Expanded dynamic MSE fell from 4472 to 4450 ×10⁻⁶ but correlation decreased from .209 to .200. On expanded shear the issued clock moved back on average by 0.34 frames, with 1.25-frame RMS; on Rayleigh–Bénard it moved forward by 0.11 frames, with 0.89-frame RMS. The bounded window caused clipping on 3.4% and 4.8% of all space/component/lead coordinates in these two domains. The plotted 5:2 MSE and native-relative curves use all 20 measured leads. Dynamics including lag errors, fluctuation energy and direction interventions are in `temporal_dynamics.csv`, `clock_domains.csv`, and `time_interventions.csv.gz`.

The independent three-seed numerical check confirmed the spatial warp's narrower benefit. Its physical MSE was 1.39% lower than direct on the numerical geometries [1.06, 1.79], 1.36% higher on expanded sources [0.27, 2.78], and unchanged on original source (−0.002% gain). The overall criterion worsened by 0.55% [gain −1.52, 1.57]. At seed 42 its aggregate gain versus direct was −0.25% [−1.51, 2.35] at 900 updates and −0.62% [−1.94, 1.85] at 1800. A hindsight-only diagnostic allowed one zero or integer shift within ±2 pixels per 8×8 tile and group of four adjacent leads, holding the learned additive term fixed. Its original/numerical/expanded errors were 107.57/1129.81/7657.51 ×10⁻⁶, below the legal spatial model's 126.09/1478.20/9177.36. Thus the shifted field family contains useful error directions, but the available input and fitted estimator did not transfer that controllability to a general point-prediction advantage. The oracle is isolated from training, selection and issue.

## Issue, cost and decision

`frozen_heads.FrozenHeads.from_centers(x,fields,affine,hist_affine)` returns the four source-frozen candidate and comparator fields. The corrector-only medians on a shared A100 at batch one were 1.08 ms for direct, 1.78 ms for the spatial warp and 2.08 ms for the clock. Whole-issue medians were 277, 257 and 281 ms respectively over eight interleaved repeats. The X-only clock took a median 157 ms and executed zero native stages. The other three used exactly one native issue with labels 99, 66, 33, 0. The frozen library and raw-field paths verified all leads to within 1.35 ×10⁻¹⁰ in framewise MSE on the original two-window audit. See `freeze_900.json`, `freeze_900_audit.json`, `issue_audit.json` and `issue_cost.csv`.

The project coordinator received the frozen exploratory candidates before independent evaluation. The source-only result supports continued comparison against the simpler smoothing control if the mechanism is studied further. Evidence for universally beneficial local phase recovery or an advantage over the strongest published competitor remains insufficient. This directory contains no evaluations on NTNU or MeshGraphNets.

The complete source package contains 16 trained heads, 17,100 optimizer updates and 205,200 supervised sample presentations, plus one discarded diagnostic step. The 119,040 recorded per-model frame losses cover all 372 source-validation windows for every fitted model. Run `bash reproduce.sh verify` to audit the release; `bash reproduce.sh retrain` creates an isolated temporary training copy and preserves the released weights. No new facility data are needed for either command.
