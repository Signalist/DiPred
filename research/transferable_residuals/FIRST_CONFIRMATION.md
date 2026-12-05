# First prospective confirmation wave

One frozen DiPred trajectory and four native denoising evaluations produce twenty future velocities from twenty observed fields. A 233,248-parameter one-pass location head predicts the error of the frozen strong direct forecast. Training divides each coordinate's squared residual by a source-trained conditional variance. All targets are observed training outcomes. The model does not imitate the flow. The primary outcome uses physical MSE, with equal file weight within each geometry. Seeds represent training repeats, not independent test files.

The source decision froze three weights at 2250 updates, the competitor identities and the protocol in `freeze_confirm.json` at `a7ae8d8`, before decoding the selected velocity fields. Held Re groups are disjoint from the reserved second panel within each geometry. Each of 27 files contributes two origins. The archive and geometries have use history. The selected records were screened against the recorded prior evaluations. Upstream FNO membership is unverified. FSI acquisition spacing is one index with unknown physical seconds.

| Geometry | Files | Gain vs Native | vs SimpleRes | vs strong direct (95% file bootstrap) | vs released linear | vs paired wide flow K8 |
|---|---:|---:|---:|---:|---:|---:|
| Controlled cylinder | 10 | 7.37% | 6.98% | 6.91% [5.62, 8.95] | 5.83% | 1.05% [−0.75, 2.47] |
| Cylinder | 12 | 5.55% | 5.71% | 4.35% [2.83, 6.56] | 3.82% | 4.01% [2.21, 5.64] |
| Fluid–structure interaction | 5 | 0.97% | 5.58% | 3.45% [2.38, 5.29] | −1.28% | 7.96% [1.13, 11.87] |

Gain is 100 × (1 − candidate MSE / competitor MSE). Averaging the MSEs of three separately issued predictions assesses training variability. It does not construct a test-time ensemble of the three point heads. The corresponding reductions in within-window dynamic MSE versus strong direct were 6.71%, 5.38% and 4.66%. For the principal three-seed estimate all 27 files improved against strong direct. Group-level bootstrap, seed-specific outcomes, leads and mean-field scores are in `confirm_point_pairs.csv` and `confirm_point.csv.gz`; bootstrap intervals with only five clusters are imprecise.

The regional D/T table scores one set of 32 iid full fields per method. No iid score uses paired noise. Against a simple separable Gaussian with the same scale but zero incremental location, the learned precision location reduces six-query average normalized CRPS in each geometry. The directly fitted scalar query law remains competitive on ordinary cylinder. See `confirm_query_pairs.csv` for `pin95`, coverage and width, and `confirm_fields.csv.gz` for marginal scores. The deterministic point, iid single sample and iid distribution have separate tables.

The empirical conclusion concerns the training loss and cost of recovering useful point forecasts. It does not establish a new weighting algorithm or improved sample dependence. Stabilized batch inverse-variance weighting is a direct competitor. The physical-MSE head's seed-42 validation-selected checkpoint is the initial zero update; extended raw-physical training curves and endpoint controls remain in the source study. The prospective DiPred-direct comparison is primary. Transfers to native-centred DiPred and FNO are stress tests.

From this directory run `source setup.sh`, then `python external_data.py confirm`, `python score_locked_panel.py confirm` and `python plot_panels.py confirm`. Use `python mean/issue_mean.py --help` for issuing a forecast from an observed input array. Cache manifests contain input and target hashes and model identities; raw flow-field caches stay local. `confirm_leads.csv` and the two 5:2 plots per geometry contain all twenty measured leads.
