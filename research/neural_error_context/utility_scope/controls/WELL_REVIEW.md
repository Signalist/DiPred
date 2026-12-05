# Independent review of the two registered periodic-shear panels

The prescribed point comparison failed on both external panels. The 1,200-update field had physical MSE 1,898.8 and 1,021.9 in units of 10⁻⁶, versus 1,491.2 and 460.6 for the budget- and objective-matched affine combination. This gives −27.33% and −121.89% gain under the frozen definition. At 2,400 updates the losses against matched affine remained −16.63% and −56.11%. The result held across the three field seeds against the ordinary affine control. The lower error of the field relative to native DiPred on both panels remains compatible with a large disadvantage against existing history predictors.

Each panel contains two prespecified Reynolds numbers, three originally selected files per Reynolds number, one embedded trajectory per file and two disjoint windows per trajectory. Inputs and targets span 20 consecutive velocity snapshots each. The registered file-weighted result uses every selected trajectory and lead. Each score release had 79 point methods, 12 windows and all 20 leads. Recomputing native, strong direct, SimpleRes, persistence and the single increment AR from the archived physical inputs, forecasts and targets reproduced all their per-lead MSEs within 7.2×10⁻⁹. The temporal mean–fluctuation decomposition closed within 2.1×10⁻⁹ on all methods. The official raw tables were only read.

## Where the field lost

Relative to matched affine, excess MSE on the first panel was 407.6×10⁻⁶, comprising about 349.7 from the temporal mean and 57.8 from fluctuations. On the second it was 561.3×10⁻⁶, comprising about 493.5 from the temporal mean and 67.8 from fluctuations. The mean shares were 85.8% and 87.9%. This is a failure of both the forecast center and temporal fluctuations.

The following table gives the field's percent gain over the indicated control; positive favors the field. Origin 0 observes the first 20 frames, and origin 160 observes frames 161–180 in one-based numbering.

| Panel | Re | Origin | Matched affine | History-only refit | Single increment AR | Empirical historical mixture |
|---|---:|---:|---:|---:|---:|---:|
| First | 100,000 | 0 | −27.6 | −29.6 | −41.8 | −28.4 |
| First | 100,000 | 160 | +51.1 | −8.3 | −33.5 | −10.1 |
| First | 500,000 | 0 | −64.6 | −144.0 | −129.6 | −149.5 |
| First | 500,000 | 160 | +89.0 | +0.9 | −48.3 | −39.0 |
| Second | 10,000 | 0 | −12.5 | −23.9 | −47.5 | −81.4 |
| Second | 10,000 | 160 | +83.3 | −21.2 | +4.7 | +5.6 |
| Second | 50,000 | 0 | −347.9 | −633.0 | −995.1 | −842.1 |
| Second | 50,000 | 160 | +41.0 | −15.5 | +10.0 | +20.4 |

Later windows favored full over matched affine at all four Reynolds numbers. Full lost to its history-only refit in three of the four late comparisons. The same four late cells gave mixed changes against increment AR. The late sign reversal against affine therefore offers no dependable basis for switching on the proposed backbone updates. Removing backbone-dependent fields and retraining improved aggregate MSE by a large margin on both registrations. A versus its own X-only refit gave +0.75% and −19.68%; B versus the separate pure-history anchor gave −3.37% and −21.40%.

Single increment AR uses a four-lag ridge fit to past velocity differences per trajectory and component across spatial sites, stability adjustment and integration from the last measured field. Its MSE of 1,321.7×10⁻⁶ was the lowest among all 79 methods on the first panel. On the second panel its 285.5×10⁻⁶ was much lower than full, and the six-expert Synapse-style history control at 230.5×10⁻⁶ had the lowest observed whole-panel result. These are two frozen controls; no method routes by retrospective panel rank. Full improved on its own power-only and raw-action retrains but missed the primary competitor and simple history references. The gains against its own ablations give no qualifying deployment result.

## Velocity identity and transfer scope

All 24 downsampled histories, targets and complete 40-frame windows had distinct byte hashes. Within the second panel at Re 10,000, the Schmidt 0.1 and Schmidt 1 files produced effectively the same velocity trajectory in both windows. Their complete physical fields differed by relative RMS 4.65×10⁻¹⁰ and 9.06×10⁻¹⁰. The nearest other window pair had relative RMS 5.64×10⁻⁴. Treating a pair of original files as one velocity cluster when both starts have relative RMS below 10⁻⁶ leaves five velocity clusters for this sensitivity. The field's loss against affine was −121.89% with velocity clusters equal, and −96.11% with Reynolds numbers equal and velocity clusters equal within each number. Exact and near matches remain in the primary file-weighted estimate. Two Reynolds values per panel limit extrapolation and interval interpretation. The four signs above do not establish a universal failure of neural residual prediction.

## Secondary probability outcome

With 32 common residual members and six fixed queries, the primary field's mean normalized CRPS was 1.4610 / 1.5498 versus 0.9707 / 1.0502 for matched affine and 0.6729 / 0.8396 for the empirical center. Its nominal 90% coverage was 72.2% / 62.5% versus 84.7% / 81.9% for empirical. Unnormalized CRPS, width, individual query scores and pinball losses are retained by Reynolds number and origin. These different query scales make raw averaging and normalized averaging rank some methods differently. The frozen aggregate probability diagnostic did not rescue the primary result.

Run `python new_panel_review.py well_confirmation well_replication` and `python well_pair_sensitivity.py` after sourcing `controls_env.sh`. The independent outputs include whole-window, per-file, per-Re, start-specific and query-specific values, checksums for issued score files, raw forecast recomputation, and all pairwise velocity-window distances.
