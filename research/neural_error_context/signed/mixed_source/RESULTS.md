# Mixed-source 20-to-20 full-field correctors

Providing the frozen DiPred trajectory to the full-field network reduced 20-frame physical MSE by 7.79% [6.25, 9.60] against a retrained, equally sized history-only network on the common source validation. All three matched training seeds improved on both source populations. Mixing genuine numerical source files into training improved the same model by 60.09% [53.49, 66.91] across the two populations, with an 18.44% loss on the original source. The additional value attributable to explicit signed prefix errors was much smaller. Signed beat raw prefix inputs by 0.54% [0.21, 0.92] in the source aggregate, matched the ordinary supervised head on that aggregate, and matched squared and spatially/temporally mismatched support at seed 42.

## Fixed protocol and source validation

Each issuance consumes 20 observed vector fields and returns 20 physical forecasts. The full network reads the strong BIV forecast q from one four-evaluation DiPred trajectory and three solely observed-history forecasts. H is the learned history-risk forecast, E uses inverse empirical forecast risk, and S is the source-trained spectral history model. A local convolutional head predicts both spatially varying mixture weights and a free correction in physical units. The X-only control replaces the q slot by S throughout training and deployment. Each head has 119,164 parameters. The raw control removes the explicit signed prediction errors from the historical cutoff records. The shared reference forecasts still contain their own historical error information. The ordinary generic head reads signed values using learned mean pooling in place of query-dependent matching.

Original fit used 899 windows from 31 files and held 60 windows from 15 files and three whole source conditions. The numerical source used 1,104 windows from 138 files across four domains and two sampling cadences, and held 240 windows from 30 other files. Data identities and original file ledgers are recorded in the source cache manifests. Within a population, domains and then files are equally weighted. Mixed training draws four records per population per update. Original-only training draws all eight records from the original source. Both optimize end-to-end supervised physical MSE divided by a fixed 0.02². Training sees true future values only as targets. The validation criterion assigns half the weight to each population, then averages its domains and files. We freeze one checkpoint per run from a 1500-update budget. Training seeds 42, 7 and 109 were registered before their comparative results became available.

Physical MSE below is multiplied by 10⁶. For replicated arms entries are the average risk of separately issued models. Figures and intervals do not average the predictions of multiple seeds.

| Model | Seeds | Original held | Numerical held | Equal-side risk |
|---|---:|---:|---:|---:|
| Original-source full field | 3 | 123.63 | 4140.93 | 2132.28 |
| BIV q | fixed | 123.02 | 4168.27 | 2145.65 |
| Empirical E | fixed | 250.34 | 3940.57 | 2095.46 |
| Spectral S | fixed | 180.60 | 2543.57 | 1362.09 |
| Source-fit global four-field convex weights per lead/component | fixed | 158.12 | 2471.23 | 1314.68 |
| Learned local four-field convex weights | 3 | 127.22 | 2088.40 | 1107.81 |
| Same capacity, X only | 3 | 183.26 | 1662.23 | 922.75 |
| Ordinary residual on S | 1 | 163.16 | 1695.16 | 929.16 |
| Ordinary residual on q | 1 | 135.75 | 1696.70 | 916.23 |
| Signed field, fixed projected free output | 1 | 133.17 | 1823.57 | 978.37 |
| Raw support field | 3 | 149.34 | 1561.72 | 855.53 |
| Ordinary pooled support field | 3 | 147.59 | 1558.57 | 853.08 |
| Squared support field | 1 | 144.70 | 1551.67 | 848.18 |
| Mismatched support field | 1 | 145.62 | 1548.62 | 847.12 |
| Signed full field | 3 | 146.43 | 1555.35 | 850.89 |

All mixed model rows have the same sampler and budget. The signed model's gains over X-only were 20.10% [15.21, 23.58] on the original source and 6.43% [4.95, 7.90] on the numerical source. The signs of the free output trade-off reversed against the learned four-field convex model. It cost 15.10% [11.43, 18.15] on the original source and gained 25.52% [20.66, 31.07] on the numerical source. Signed versus generic was +0.26% [−0.06, 0.63] overall. The comparisons against incorrect pairing and squared errors were −0.08% and +0.05% respectively at seed 42. Each source interval uses 5,000 paired file bootstraps stratified by population and domain. Seeds, windows, leads and pixels do not contribute additional independent files.

## Previously opened geometries

The following table gives actual per-file-then-seed risks on the fifth previously used panel, restricted to unique file contents. All five historical panels together contained 162 registered file exposures and 160 distinct contents. Full results from the earlier cohorts and both inclusion rules are in `trajectory_pairs.csv`. The domain labels distinguish numerical and observational versions. This table supplies developmental evidence.

| Fifth-panel geometry | Files | Native | SimpleRes | BIV | S | Full | X only | Local blend | Full gain vs X only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Numerical controlled cylinder | 4 | 2469 | 2469 | 2266 | 2138 | 1333 | 1611 | 1646 | +17.27% |
| Numerical cylinder | 10 | 4245 | 4385 | 4053 | 2659 | 1084 | 1172 | 2317 | +7.49% |
| Numerical foil | 10 | 1890 | 1971 | 1743 | 617 | 632 | 618 | 640 | −2.27% |
| Numerical FSI | 9 | 3070 | 3092 | 2859 | 521 | 276 | 303 | 388 | +8.85% |
| Observed controlled cylinder | 4 | 947 | 929 | 854 | 681 | 664 | 717 | 653 | +7.37% |
| Observed foil | 9 | 758 | 648 | 561 | 21 | 26 | 20 | 27 | −27.52% |
| Observed FSI | 9 | 2264 | 2286 | 2135 | 193 | 162 | 156 | 161 | −4.06% |

Against its own X-only retrain, the full model reduced demeaned dynamic MSE on numerical controlled cylinder by about 13%, numerical cylinder by 3% and numerical FSI by 5%. It increased demeaned dynamic MSE on observed foil by about 19% and observed FSI by 9%. Numerical cylinder and FSI still had slightly worse first frames. Gains on the mean field exceeded gains in the time-varying part in these cylinders. Current evidence does not establish a residual recurrence or benefits for all frame increments. Measured first/first-five/last-five, lag-one, lag-four, fluctuation and correlation values are in `file_seed_risks.csv.gz`. All seven geometries have actual 20-lead MSE and relative-to-Native curves at 5:2 in this directory. `twenty_leads.csv` also carries the published direct, spatial difference and wider flow comparator where their release covers the same files.

## What the full field uses

Matching input and capacity removes the simplest X-only explanation. Negative-control interventions further distinguish the native waveform from its scale at fixed seed-42 weights. On the original held source, replacing q with S increased physical MSE from 143.7 to 189.0, and transplanting a different file's temporally reversed, RMS-matched q evolution increased it to 244.7. Mispairing the signed support at fixed weights yielded 144.2. On numerical held cylinder the corresponding values were 970.6, 1629.7, 2485.5 and 1000.5. The donor intervention is a diagnostic using other samples' predicted fields. Independent X-only, generic and raw retraining provide the substantive comparisons.

On the reused numerical cylinder panel the full three-seed risk was 1084. Removing the component perpendicular to three candidate difference fields led to 1876. Clipping the prediction back to the local coordinatewise candidate range led to 1904. A stronger check grants an oracle independent convex coefficients for every sample, coordinate, lead and velocity component, using the actual target to attain the lowest possible error from q/H/E/S. Even the oracle's risk was 1510, leaving a 28.18% [9.06, 36.32] gain for the full field across ten files, six individual file wins. The source numerical-cylinder estimate was 15.07% [−1.06, 26.88] across eight files. Other geometries stayed above their oracle floors. Adding observed mean, last, drift, level-AR, increment-AR and spectral history forecasts to the oracle lowered its numerical-cylinder fifth-panel floor to 554. Performance beyond the four supplied reference fields therefore has a concrete boundary. Both oracle calculations are offline and cannot be used for issuance. Details are in `hindsight_convex_bound_leads.csv.gz` and `oracle_bound_pairs.csv`.

Two X-only legal diagnostics used source-fit median cutoffs for q/S disagreement and relative historical motion. The observed-history last-versus-mean backtest also separated quiet foil windows in several strata, while both its high and low strata lost to the X-only retrain on observed foil. Observed FSI and cylinder had similar persistence decisions with opposite backbone utility. File counts within bins are small and a file may contribute to both. These diagnostics give counterexamples to a simple deployable switch. See `q_utility_within_domain.csv`.

## Issuance and records

From `research/neural_error_context`, issue a physical 20-frame velocity block with the following command.

```bash
python signed/mixed_source/issue_mixed.py observed.npy output.npy --registry three_seed_freeze.json
```

The input may be one sample shaped [2,20,32,64] or a batch [B,2,20,32,64] and the result retains the explicit batch dimension. The imported callable `MixedFields(tag,registry).predict(x,b,v)` takes physical CUDA batches and consumes an existing one-trajectory prediction. The complete path uses four denoising evaluations. The X-only model skips DiPred. The fresh command-line process succeeded from an environment without a preconfigured PYTHONPATH, and the cached and end-to-end implementations agreed within 4.48×10⁻⁸. On a shared A100, 15 synchronized batch-one runs had median latencies of 52.5 ms end to end, 42.3 ms starting from cached x/b/v, 40.8 ms for the X-only retrain and 38.2 ms for S alone. An earlier concurrent timing run was slower for all methods. Both sets of raw timings are retained, so the apparent deployment gain should be checked under isolated load.

`registration.md` gives source selection and independent replica rules. `reproduce.sh` reproduces training, evaluation and inference checks. `runs.jsonl` and the per-tag CSV files preserve weight hashes, wall time and every optimization update, including source validation values every 150 steps. `scheduling_interruption/` retains short interrupted prefixes that were restarted for evaluation ordering. `sim_validation_cache.log` records an early failed attempt before the file ledger existed. Successful validation used the final exact-content ledger. Predictions and raw flow caches stay outside Git.

The primary 1500-step sources and all direct comparators are frozen in `first_freeze.json`, `controls_freeze.json`, `three_seed_freeze.json` and `data_rep_freeze.json`. The final independent confirmation and replication are owned by the central v5 package. No files from those two evaluations participated in fitting, source choices or the analyses here.

## Wider expert library and bounded training

A ten-reference network trained on the same 50:50 source mixture and 1500 updates has 121,707 parameters. Both competitors receive all ten actual physical fields and the same signed historical support. Their heads are identical except for whether the free output is used. The pure convex network reached 135.87/1950.55 on the original/numerical sources. The matching broader network with a free field reached 152.20/1606.39. Expanding the library improved the learned convex competitor on the numerical source by 6.62% relative to the four-reference seed-42 mixture. The four-reference full model continued to improve numerical source MSE by 20.44% against this broadened convex competitor. The original source preferred the broader pure mixture by 5.73%. On the fifth numerical cylinder panel, the original full model beat the ten-reference learned combination by 45.90% and the ten-reference free-field variant beat its identical pure-combination control by 39.08%. On the held observational FSI the original full model was 6.90% worse than the larger learned combination. These comparisons use one optimization seed and only previously opened geometries. The full file scores and per-lead errors are in `wider_library_comparisons.csv` and `wider_library_leads.csv.gz`.

At the original 1500-step budget the seed-42 full and X-only networks still had falling source validation loss. Each of the three matched arms was then trained from scratch for 3000 steps. Full, X-only and generic common-source risks were respectively 767.81, 846.73 and 775.80, compared with 847.79, 917.79 and 847.15 at 1500 steps. The full model's source gain against X-only increased from 7.63% to 9.32%. Against the generic pooling comparator the corresponding gains were −0.08% and +1.03%, a single-seed result. The seed-42 minima of all three longer curves were at the last update. The larger budget supports use of q after further optimization and leaves the signed-specific long-budget claim unresolved. The original candidate and independent evaluation protocol kept their 1500-step freeze. `bounded_training.csv` and `budget3000/` retain the direct endpoints, raw curves and exact source-selected weights.

The mixed-source investigation completed 37 sibling fits, comprising 34 runs of 1500 updates and 3 runs of 3000 updates, 60,000 completed updates and 480,000 sampled training windows with replacement. The earlier signed-only route has its own independent receipts. The two scheduling interruptions did not reach completed run status. `completed_training.csv` and `validation_receipt.json` record the full-run budget, logged partial updates and consistency checks. The budget is limited to these geometry, cadence, capacity and source choices. Signs can be paired correctly without materially outperforming an ordinary direct head. A domain-general backbone usefulness rule, scaling beyond 3000 updates, and claims about residual propagation remain unresolved.
