# Observed-prefix calibration of an internal neural gate

The source experiments favor the ordinary supervised field model. With the stronger history predictor, using its own historical signed forecast discrepancies to update a local neural state raised equal-population physical MSE from 733.69 to 749.20 ×10⁻⁶. The independently trained elementary regression scored 736.62. We archived the calibration mechanism and froze the ordinary model as an additional direct competitor. No external evaluation took part in this decision.

## Comparison

The table reports physical MSE ×10⁶ over all 20 issued frames. Each original or numerical file contributes equally inside its domain. The two source populations have equal weight, with the four numerical domains equally weighted within their population.

| Method | Original source | Numerical source | Equal populations |
|---|---:|---:|---:|
| Frozen DiPred | 130.54 | 4294.20 | 2212.37 |
| Published full seven-field affine, 2400 steps | 124.45 | 1405.87 | 765.16 |
| Published full signed model, seed 42 | 124.80 | 1370.05 | 747.43 |
| FFORMA6 historical reference | 218.84 | 2487.15 | 1352.99 |
| FFORMA6 + signed Gauss–Newton | 152.00 | 1612.41 | 882.20 |
| FFORMA6 + ordinary no-update | 150.63 | 1583.28 | 866.96 |
| FFORMA6 + elementary regression | 153.70 | 1602.72 | 878.21 |
| FFORMA6 + error magnitudes | 153.07 | 1591.15 | 872.11 |
| FFORMA6 + spatially and temporally mispaired errors | 151.78 | 1606.41 | 879.09 |
| FFORMA6 + error magnitude used only by native-field head | 152.06 | 1615.32 | 883.69 |
| FFORMA6 + history only, native direction removed | 186.61 | 1663.07 | 924.84 |
| FFORMA6 + history only, active persistence direction | 187.77 | 1662.65 | 925.21 |
| FixedHistory(42) historical reference | 174.28 | 1552.59 | 863.43 |
| FixedHistory + signed Gauss–Newton | 138.49 | 1359.90 | 749.20 |
| **FixedHistory + ordinary no-update** | **138.59** | **1328.79** | **733.69** |
| FixedHistory + elementary regression | 137.91 | 1335.33 | 736.62 |
| FixedHistory + history only, native direction removed | 168.89 | 1383.19 | 776.04 |
| FixedHistory + history only, active persistence direction | 168.42 | 1365.26 | 766.84 |

The signed versus no-update gain was −1.76% on FFORMA6 (paired-file percentile 95% interval −2.78 to −0.96) and −2.11% on FixedHistory (−2.79 to −1.31). Signed versus elementary regression gave −0.45% (−0.88 to −0.05) and −1.71% (−2.52 to −0.89) respectively. The numerical decline dominated on the stronger center. Against its active X-only control the signed model gained 2.30% (1.28 to 3.65), but this comparison also changes access to the native prediction. State removal at inference alone would not recover the result of retraining.

The frozen ordinary competitor improved numerical source MSE by 3.01% (0.17 to 4.90) over the prior full signed competitor and worsened original-source MSE by 11.05% (5.56 to 15.11). Its equal-side gain of 1.84% had an interval of −1.40 to 3.92. Both competitors merit separate reporting. All intervals resample whole files within each population and domain with 5000 paired replicates. They describe this source selection cohort at one seed.

## Where the update loses forecast value

The same neural operator predicts after two observed cutoffs. At 8 and 12 observed frames, its own forecast discrepancies and analytic Jacobian estimate three parameters for each 8 × 8 spatial tile. These parameters enter its nonlinear hidden gate at the full 20-frame query. A free local neural output and a separate learned term along the single issued native field are available to all full models. The ordinary model gets a same-size MLP to infer its gate directly from the query. The elementary regression combines a learned MLP with the same signed right-hand side and a scalar scale in place of solving the full local normal equations. At a truncated cutoff, immutable 20-slot references take first-observation left padding. The neural operator consumes the actual available prefix length. No short native rollout is issued.

The following frozen-weight diagnostic selected a nonnegative step per tile using only the observed support error, with zero among the allowed steps. For the chronological check, calibration uses only the four observed values after cut 8 and issuance at cut 12 forecasts the eight still-held-out values. The outer comparison uses all observed support, as it would in deployment.

| Center and population | Fitted suffix, before → line search | Next chronological suffix, before → line search | Outer signed model → line search |
|---|---:|---:|---:|
| FFORMA6, original | 168.4 → 148.4 | 131.3 → 134.3 | 152.0 → 163.7 |
| FFORMA6, numerical | 1986.6 → 1753.9 | 1581.2 → 1659.2 | 1612.4 → 1744.2 |
| FixedHistory, original | 155.7 → 143.0 | 119.7 → 121.6 | 138.5 → 143.1 |
| FixedHistory, numerical | 1861.0 → 1703.5 | 1375.2 → 1403.6 | 1359.9 → 1497.4 |

The nominal trained FFORMA6 update was much smaller. On the numerical population it decreased observed-suffix error from 1986.6 to 1932.4 and subsequent chronological error from 1581.2 to 1579.0. Its pure history forecast still worsened from 1806.4 to 1810.3. The stronger center learned a negative global multiplier; zeroing its multiplier at the same weights changed numerical outer MSE only from 1359.9 to 1361.7. The independently refitted ordinary model reached 1328.8. Improving measured retrospective fit alone did not transfer across origins for this predictor and parameterization.

An isolated hindsight check held the native term fixed and fitted those same internal directions against the real outer target. At the same per-tile latent norm as the legal update, numerical MSE with FixedHistory could reach 1346.6 versus the issued 1359.9. Allowing bounded larger parameters gave 1163.5. The corresponding original-source values were 137.4, 138.5 and 120.2. The mean cosine between the issued field change and that hindsight direction was 0.009 on numerical files and 0.003 on original files. This locates a concrete direction-transfer problem while leaving other state families and legal estimators open. Future-target fits are retrospective diagnostics only.

## Dynamics, costs and scope

| Strong center and population | Frame 1 | Frames 1–5 | Frames 16–20 | Mean-field error | Dynamic error | Lag-1 error | Lag-4 error | Fluctuation energy | Fluctuation correlation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Signed, original | 18.29 | 59.63 | 194.87 | 47.57 | 90.92 | 28.30 | 190.62 | 62.86 | .572 |
| Ordinary, original | 17.78 | 59.41 | 194.91 | 47.25 | 91.34 | 28.36 | 191.43 | 63.34 | .570 |
| Signed, numerical | 165.31 | 496.91 | 2061.18 | 365.44 | 994.46 | 373.88 | 2072.72 | 2173.69 | .746 |
| Ordinary, numerical | 166.57 | 470.03 | 2020.02 | 358.48 | 970.31 | 359.83 | 2014.54 | 2204.51 | .744 |

All columns except correlation use ×10⁻⁶. Target fluctuation energies were 148.86 and 3206.16. Numerical correlation changed little, while both early-block and late-block errors grew with calibration. Per-issue, per-frame values and interactions with each numerical domain are in `physical_leads.csv.gz` and `dynamics_domains.csv`. Each domain has two measured 20-frame plots, with a 5:2 aspect ratio and no interpolated points.

There were 31 original training files (899 windows) and 138 numerical training files (1104 windows), with 15 original selection files (60 windows) and 30 numerical selection files (240 windows). Each update sampled four windows from each training population with equal domain and file weighting. All 13 arms had 22,959 parameters, 900 AdamW updates and 7200 training sample presentations. The common training objective used 75% outer MSE and 25% observed-suffix MSE on a fixed 0.02² scale. The source-only physical outer criterion selected step 900 for every arm. This one-seed screen used 11,700 updates, plus a separate 16-step real-batch gradient check. An endpoint selection does not establish convergence or rule out a different operator succeeding.

The batch interface accepts physical tensors `x,b,v` of shape [B,2,20,32,64]. The strong ordinary competitor uses only x and b, makes zero additional native calls and needs one full-window historical reference. Standalone issue runs one native trajectory with the four original denoising labels 99, 66, 33, 0. The active X-only control ran zero native stages. In eight randomly interleaved batch-one standalone trials on the shared A100, the median was 111 ms for ordinary and 333 ms for signed around FixedHistory. The FFORMA6 medians were 55 and 169 ms. Raw observations are in `issue_cost.csv`. Timing includes the appropriate history references and native issue and depends on shared load. The audit matched source-cache and live issue to 3.86 ×10⁻⁶ maximum field difference across tested heads. The standalone CLI matched live Python exactly in its audited example.

## Reproduction and handoff

Run `bash reproduce.sh` from this directory with access to the versioned source data dependencies. `PROTOCOL.md` records selection and follow-up decisions, `runs.jsonl` and `strong/runs.jsonl` record weights and per-run durations, and each `*_curve.csv` retains raw losses, gradient norms, parameter magnitude and validation history. `freeze.json` and `strong/freeze.json` lock all 13 source models. `positive_windows.csv`, `mechanism_windows.csv` and `privileged_windows.csv` preserve each diagnostic separately for both centers.

`PLAIN_COMPARATOR.md` documents the frozen ordinary batch predictor and required source checkpoints. Its standalone weights are `strong/no_update_42_900.pt` with SHA256 `3ce0aa296ded87e311bc3bc5980ea51cc7a85bcf66d4de437ebf665edb548f96`. Only this ordinary comparator was handed off for parallel external comparison. The signed mechanism failed the prespecified ≥1% common-source gain against its stronger matched comparator at both centers.
