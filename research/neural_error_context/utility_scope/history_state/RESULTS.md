# Does the historical predictor's own multi-step error improve a strong issued field?

A supervised history transition learned genuine dynamics inside observed windows. Adding its measured signed errors to a second neural corrector yielded little independent improvement on the two held source populations. At 900 updates the signed head reduced MSE by 5.00% [4.15, 5.67] against frozen A. The matched no-hindcast head did better. At 1800 updates signed regained 0.69% [0.04, 1.12] over no-hindcast and still had 1.74% higher MSE [0.28, 3.89] than a single direct A trained for 3000 steps. The registered advancement rule required at least 1% against the strongest same-budget plain alternative, with limited damage on either source. No new-data panel was opened.

## Model and supervision

Unlike the preceding fixed eight-frame, horizon-specific decoder, a 9,586-parameter variable-length encoder combines every observed frame and transition with learned channelwise time constants. A shared spatial state transition then generates velocity changes for each subsequent frame from its own preceding prediction. The history model trains exclusively on observations X. At each update both source populations contribute four samples with uniform domain and file sampling. A random observed cut between 4 and 17 and a random subsequent horizon within X provide real multi-step supervision. The matched bidomain validation uses cutoffs 6, 10, 14 and all their observable targets. This selects the history model at update 1350 from 1500 steps without ever scoring the outer future to choose it. The selected physical internal risk is 176.75/2428.40 on the original/numerical held sources versus 299/6205 for its initial persistence forecast. The largest possible training-only rollout at a single observed cut is 16 steps. Forecasts extend to 20 by reusing the same transition. This extrapolation remains a limitation.

For each later issue, the identical frozen model produces the 20-frame prediction on all X and predicts from each shorter observed prefix. Measured historical error is observed velocity minus the predictor's own previous rollout. Four lead bands span 1–2, 3–5, 6–9 and 10–14 frames. We estimate their local signed means and second moments. The corrector sees the learned history prediction, the established spectral and other history forecasts, q from the original four-evaluation backbone, and its strong frozen A prediction. A learns from the same historical source data as the previous campaign. The downstream target alone is y. The neural head predicts a free local spatial correction, coefficients for framewise reference disagreement, and a lead-dependent weighted residual state. All incremental branches except the strict convex comparator equal zero initially. The square, no-hindcast, sign-mispair and history-only retrains use the same 123,910-parameter architecture. No-hindcast replaces measured errors with the causal history predictor's previously forecast mean displacement and its square. Generic receives the same numeric signed/variance inputs and learns an ordinary spatial CNN readout. X-only starts from the independently trained frozen history-only A and issues zero native trajectories. A difference versus X-only therefore includes the native trajectory's use by the underlying anchor.

## Source validation

Original fit and validation cover 31 and 15 source files. Numerical fit and validation cover 138 and 30 separately registered files. All signs below refer to reductions in physical MSE, displayed in units of 10⁻⁶. The aggregate weights both populations equally, then their domains and files equally within each. Paired 95% intervals use 5,000 file bootstrap replicates stratified by source and domain. The whole field training, timing, and budget extension use seed 42. A single learned history model is frozen for every arm.

| Predictor | Original | Numerical | Equal-side MSE |
|---|---:|---:|---:|
| Native | 130.54 | 4294.20 | 2212.37 |
| Strong spectral history S | 180.60 | 2543.57 | 1362.08 |
| Shared neural history alone | 256.8 | 3774.0 | 2015.4 |
| Published exact 12-field mixture on the mixed sources | 128.20 | 1946.80 | 1037.50 |
| Frozen 1500-step A | 143.66 | 1551.93 | 847.79 |
| Frozen 1500-step X-only A | 182.63 | 1652.94 | 917.79 |
| Matching local convex update, 900 | 143.20 | 1529.74 | 836.47 |
| Matching X-only free update, 900 | 179.96 | 1520.30 | 850.13 |
| Generic same-input field CNN, 900 | 145.05 | 1468.92 | 806.98 |
| Mispaired signed errors, 900 | 144.62 | 1462.86 | 803.74 |
| Squared error without sign, 900 | 146.08 | 1460.69 | 803.39 |
| Without retrospective errors, 900 | 145.18 | 1457.76 | 801.47 |
| Signed update, 900 | 144.51 | 1466.34 | 805.42 |
| Without retrospective errors, 1800 | 144.65 | 1428.53 | 786.59 |
| Signed update, 1800 | 145.53 | 1416.83 | 781.18 |
| Single direct A trained for 3000 steps | 139.26 | 1396.35 | 767.81 |

At 900 steps the sign gain against the generic head was 0.19% [−0.15, 0.61]. Relative to removing the hindcast errors the gain was −0.49% [−0.74, −0.20]. The common source aggregate favored q-enabled over X-only by 5.26% [3.01, 7.89]. The exact convex library provided stronger original-source results than the incremental fields. The extended direct A has 119,164 trainable parameters and uses no auxiliary learned history model. Both extended 1800-step heads selected their last update, so a global optimization or asymptotic claim is unsupported. `source_scores.csv`, `source_file_scores.csv`, `source_domains.csv` and `source_pairs.csv` cover each comparator. Raw per-lead, dynamic, lag-one, lag-four, and fluctuation diagnostics are in `source_physical_leads.csv.gz`. Five 20-lead MSE plots and five Native-referenced plots share the 5:2 plotting aspect.

At the signed model's fixed 900-step weights, mispairing lead and spatial coordinates raised numerical risk from 1466.34 to 1506.42. Replacing signs by root mean square raised it to 1528.88, although the independently retrained square model reached 1460.69. At 1800 steps, fixed-weight mispairing increased numerical risk from 1416.83 to 1512.30. The model depends on its measured support, while a retrain can largely recover the predictive performance without matching those signs. At 900 steps signed versus no-hindcast had 0.79% worse window-mean MSE, 0.51% worse demeaned dynamic MSE, 0.32% better lag-one MSE and 0.40% worse lag-four MSE on the numerical validation. These metrics use identical files and weights.

## Transfer of residual direction

Independent probes fit separate, regularized low-dimensional least-squares readouts by target lead and velocity component using only training files. Equal domain/file/side weights and identical coordinates are used for both forecast families. The common predictors include observed historical motion, measured second moments and legal forecast disagreements. Adding the four signed mean errors, or temporally/spatially mispairing them, provides the explicit control. All 20 output leads and all physical coordinates are evaluated on source validation. The probe is separate from the issued corrector.

| Forecast error to explain | Input to probe | Original | Numerical |
|---|---|---:|---:|
| Own history forecast | Common | 162.23 | 2382.33 |
| Own history forecast | Common + signed | 166.23 | 2326.46 |
| Own history forecast | Common + mispaired | 162.66 | 2376.42 |
| Frozen A | Common | 143.84 | 1550.07 |
| Frozen A | Common + signed | 143.99 | 1547.90 |
| Frozen A | Common + mispaired | 143.91 | 1550.07 |

Within this low-capacity readout, correctly aligned signed information improved numerical-source prediction of the history model's own remaining error by 2.35%. On the stronger A it added 0.14%. Both original-source comparisons degraded. The learned history prediction also underperformed S outright. The results isolate weak transfer of this historical model's remaining error to A, substantial improvement available to a generic extra update, and an original-source counterexample. The evidence leaves open other history mechanisms, and an unmeasured discrepancy in regimes where the history model itself would be stronger.

## Reproduction and cost

Run `bash reproduce.sh` from this directory for training, validation, source-only diagnostics and the independent command-line check. For fields already issued by the frozen backbone, `HistoryIssue(tag).from_issued(x,b,v)` accepts physical CUDA batches [B,2,20,32,64]. For an observed NumPy array, execute `python issue_history.py observed.npy output.npy`. The issued research default is the signed 900-step arm. Source-verified weights and hashes for all budgets are in `freeze.json`. Input-cache and frozen-weight identities are in `source_identities.json`.

The actual full CLI matched the live Python output exactly on one real source sample. Starting from the online cached x/b/v inputs differed from live issuance by at most 5.97×10⁻⁸, and the offline training batch preparation differed by 6.75×10⁻⁶ in the largest individual physical value. Reversing the first 12 observed frames with the final eight held fixed changed the history forecast by 0.00270 at its largest coordinate. An identical observed prefix gave identical forecast values when only the later data changed. The native-free call ignored b/v exactly.

A complete issue performs one native trajectory and four denoising evaluations. The shared history transition executes 20 steps for the current forecast and 30 total steps for the three observed hindcasts. On the shared A100, twelve synchronized batch-one median latencies were 99.2 ms for the complete system, 86.9 ms with x/b/v available, 83.2 ms for the retrained X-only path, and 12.4 ms for all historical transition and retrospective evidence computations. See `timing.csv` for variability. Training used 1,500 history-model updates and 9,900 incremental-field updates in nine fits (seven equal 900-step arms and two 1800-step extensions). The closed-form probe adds no neural training. This branch archives a bounded source result. No source sign-specific advantage qualified for confirmation.
