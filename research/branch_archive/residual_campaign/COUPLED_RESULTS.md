# Coupled field generator

The target is the residual after the frozen strong direct predictor, e=y−v. A generated field e is added back to v. Thirty-two full members answer all six original queries. The model has 71,936 trainable parameters. Its legal encoder reads only features of the observed prefix, the single four-evaluation DiPred forecast, v and its frozen risk scale. A two-by-two orthonormal spatial Haar split creates a block common mode and three details at each physical time and velocity component. Common coefficients are generated jointly from the mixed Gaussian then transformed; their generated values enter the spatial detail decoder. The raw-pixel phase alternative has the same learnable tensors, receptive field, optimization and source selection.

## Real fitting and likelihood check

Both arms begin at their common Gaussian prior (maximum physical change 7.5e−9). A nonzero second-iteration gradient reaches each conditioning branch. The largest recovered-standard-field discrepancy following optimization is 1.5e−6; the scalar Jacobian finite-difference discrepancy is 1.8e−10. The spectral covariance action agrees with the explicit Kronecker operator to relative error 7.3e−8. Two-window fitting lowers exact standardized negative log likelihood in both arms. These are numerical checks.

For 3,600 matched updates, full source likelihood improves from 0.9884 to 0.6866 (Haar) and 0.7212 (pixels). Both source Q1–Q3 curves choose update zero. On a separate 32-member panel of the same 15 source files, terminal Q1–Q3 CRPS changes from 0.7349 to 1.0344 and 1.2319. Subtracting an independently estimated model location using 128 other generated members reduces these terminal scores to 0.7757 and 0.8029. The average generated Q1–Q3 variance in fit-normalized units is 0.5615 in the unchanged prior, 0.2259 in Haar and 0.1503 in pixels. This locates a conditional location error and excessive contraction of region-mean variability. A 3600-update decrease in per-voxel joint likelihood is compatible with both. The 128-member counterfactual is diagnostic only.

## Fit-matched projected scoring

Changing the training loss uses four independent complete-field members, fair ensemble CRPS, and fit-scaled random blocks. All six published queries retain the same definition and weighting. Training block means, signed differences and maxima are computed in a single draw; the exact boxes of the six evaluation queries do not occur among the training projections. Neither arm trains by picking a forecast member against truth. The seed-42 Haar checkpoint is selected at update 1800/2400 using source Q1–Q3 only. Both arms improve the frozen-source six-query score; gains over the raw mixed prior do not identify a Haar-specific mechanism. Cohort and seed summaries are in coupled_comparison.csv and coupled_training_summary.csv, with original-file paired intervals in coupled_pairs.csv. Inspect absolute CRPS, p95 pinball and calibration per query in coupled_queries_by_split.csv.

## Reproduction

Run from research/residual_campaign in the maintained study deployment. Source coupled_env.sh to load modules from the full checkout’s research/ and Corrector-no-gt/ directories. For a sparse checkout, set DIPRED_RESEARCH_DIR and DIPRED_CORRECTOR_DIR to those two installed directories first. The project uses checksum-verified physical-flow caches. The model-only API accepts z (122 legal channels), s (the frozen local scale), and full-field e0 from MixedPrior.sample(s,K,rng). The standalone observed-data command below issues one forecast per input window.

```bash
source coupled_env.sh
python coupled_fit.py --e0
python coupled_early.py
python coupled_fit.py --arms haarmatched pixelsmatched --steps 2400
python coupled_diagnostics.py
python coupled_score_fit.py --arms haarscore pixelscore --seeds 42 43 44
python coupled_score_fit.py --arms haarscorestatic haarscorerisk pixelscorerisk
python coupled_eval.py --arms mixed haar pixels haarscore pixelscore haarscorestatic haarscorerisk pixelscorerisk
python coupled_eval.py --arms haarscore pixelscore --seed 43
python coupled_eval.py --arms haarscore pixelscore --seed 44
python coupled_rank.py
python coupled_tables.py
python coupled_results_build.py
python coupled_latency.py
python coupled_latency_match.py
python coupled_verify.py
python coupled_curves.py
python coupled_seed_pairs.py
python coupled_manifest.py
python coupled_ledger.py
python coupled_issue.py haarscore observations.npy forecasts.npy --members 32 --weights-seed 42
```

All lower-is-better probability comparisons are by original file. Physical marginal pin95, standardized marginal pin95 and extreme-region query CRPS measure different outcomes. The three cohorts were used previously. Results at multiple origins from the same source file contribute to one paired statistical unit.

At seed 42 the source/development/historical six-query scores are 0.65183/0.48946/0.67259 with Haar and 0.66057/0.48730/0.66273 with pixels. The same mixed prior yields 0.69523/0.52833/0.74785. The published four-evaluation correlated flow yields 0.65084/0.50392/0.68730; direct 32-member scalar query models yield 0.64188/0.49552/0.67785 and their full empirical CDFs 0.62737/0.47765/0.66436. Neither full-field architecture dominates the scalar competitors on all three cohorts. Haar's gain against separable is 2.11%, 3.94%, 5.00% with paired-file 95% intervals [0.13,3.96], [1.48,5.89], [3.27,7.13]%. Against pixel the source advantage reverses on both older outer cohorts.

A matched detail decoder driven by legal context without generated common coefficients obtains 0.65727/0.49157/0.67184. Coupling thus gives gains of 0.83%, 0.43%, −0.11% in the three cohorts at this seed. With three independent 32-member panels, Haar reduces peak CRPS from the mixed prior's 0.23848/0.28120/0.31095 to 0.14326/0.12207/0.14686. Holding generated margins but restoring prior ranks gives 0.16040/0.15107/0.18230. Holding prior margins with generated ranks gives 0.23385/0.27477/0.30029. Marginal transformation therefore explains most of the peak improvement, and the full combination improves further. A positive result for the complete six-query distribution does not imply a point-MSE or voxel-level p95 benefit. The conditional rank operation is an offline paired diagnostic.

At 32 members the one-pass cache→sample medians are 11.24 ms (Haar) and 7.53 ms (pixel); full X→forecast medians are 41.72 and 41.12 ms against 50.15 ms for the old correlated flow and 35.19 ms for the axis-pair law. Timings are interleaved synchronized measurements under a shared training load. The online entry's maximum physical forecast difference from the verified cache for eight fixed-seed members of one source window is 1.00e−5 or less, with a 6.62e−6 difference already present at v. It uses the parent four-denoising-call assertion.

A fit- and source-matched test of the 122 signed condition channels replaces them with fixed local functions of the already deployed scale s, retaining all network dimensions. At seed 42 risk-only Haar gives 0.65098/0.48629/0.66396, as good as full signed Haar on these files. Risk-only pixels gives 0.66312/0.49645/0.68795 against full pixel 0.66057/0.48730/0.66273. One retained scale-only model suffices to challenge a necessity claim for signed conditions in Haar; the more favorable signed result in the pixel architecture remains a single-seed auxiliary contrast.

The dense early replay of both likelihood runs evaluated 1, 5, 10, 25, 50, 100, 150, 200, 250 and 300 updates. Neither coordinate system improved its source mean CRPS over zero updates at any of these points. In a separate latency-matched measurement, nearest median time to the 32-member Haar result was selected across feasible 8/32/64-member grids before reading accuracy. Consult coupled_matched_latency.csv for achieved time mismatch as well as the six-query score. Synchronized measurements change with the shared load; equal-member and nearest-latency results answer different questions.

## Replication and method decision

Across training seeds 42/43/44 the original-file-averaged six-query scores (source/development/historical) are 0.65175/0.48931/0.67138 for Haar, and 0.65638/0.48857/0.66439 for pixels. Relative to separable, Haar improves 2.12%, 3.97%, and 5.18%. The original-file 95% bootstrap intervals are [0.54,3.50], [1.69,6.26], and [3.50,7.20]%. Relative to pixel the corresponding gains are 0.71%, −0.15%, and −1.05%, with intervals [−0.90,2.29], [−2.41,2.37], and [−2.34,0.08]%. Against the published correlated flow, all three intervals include zero. Averaging three seeds within each file prevents a triple count of independent trajectories.

Under the identical file-balanced batch sequence, learning-rate schedule, seed, 2,400 updates and 200-step source selection of the score fits, exact likelihood selects update zero again for both coordinate systems. The terminal source Q1–Q3 scores are 0.95854 and 1.21874, despite improved NLLs of 0.72559 and 0.75370. The source Q1–Q3 optima for the projected-score models were all in the interior of this budget. These direct controls support the value of the chosen training objective for the frozen, six-query use case. Standardized voxel NLL, physical marginal CRPS, point MSE and aggregate CRPS have different optima in this family. For example, seed-averaged Haar physical marginal CRPS on source is 0.004054 against 0.003962 for the mixed prior, even as the query score falls.

**ARCHIVE the claim that two-by-two Haar common-to-detail conditioning is needed. Retain projected field scoring as a competitive distribution objective.** Two spatial scales, these transforms and frozen predicted scale delimit this negative result. Peak gains survive mostly through cellwise margins; no stable advantage over the same-capacity single-scale field model or the direct scalar model is established. Generality to broader spatial hierarchies or a new dynamical system requires additional evidence.

The candidate subproject used 34,300 of 45,000 registered optimizer updates. This includes 100 E0 updates, 7,200 full likelihood, 4,800 matched likelihood, 600 early-curve replay, 14,400 across three seeds and both projected-score architectures, and 7,200 for legal-only and risk-only retrains. The unequal-CRPS and marginal-likelihood behavior, independently estimated locations, three repeated MC panels, matched optimization and decoder retraining resolve the central question for this implementation. No further parameter sweep is warranted by these cohorts.
