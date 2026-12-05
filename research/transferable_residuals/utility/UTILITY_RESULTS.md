# Correction utility and learned path defects

On the three original source-validation conditions, a transition model trained on measured source flow adds a reproducible correction to **frozen BIV** when its centre is held fixed. Across three independently trained BIV/evolution pairs the complete 20-frame physical MSE falls from 124.154 to 122.845 in units of 10⁻⁶, a 1.054% reduction [0.699%, 1.269%]. Within-window dynamic MSE falls 0.555% [0.448%, 0.629%]. Gains are modest and concern the stated source cohorts. Data and measurements for external confirmation are maintained separately by the campaign.

## Experiment and controls

Only the 20 observed true frames X, their frozen DiPred forecast b, the original strong direct field v and the frozen local scale are needed online. Corrector output d is added to v. BIV uses a single direct neural readout. The wide-flow branch uses four fixed Gaussian draws and their negatives (eight members) and four flow evaluations per member. Both use one frozen DiPred path with four native denoising evaluations. The learned 4→1 operator predicts a velocity increment from four velocity frames. It trains on measured transitions inside source fit sequences; its checkpoint selector evaluates only transitions inside measured source histories. During deployment all 20 local histories along the already issued path are available concurrently. Each defect is the predicted increment minus the actual increment of the issued path. No prediction-window truth enters either calculation.

For the anchored BIV model, two scalar coefficients multiply the instantaneous defect and its cumulative sum. The coefficients minimize physical training MSE, with equal weight per training condition and original file. These represent two directions from a learned physical evolution operator; they require neither a reference template nor a teacher target. A condition label is never an input at issuance. The alternative six-coefficient model can also change the mean and fluctuations of the BIV correction and b−v. Fitting any global shrink is constrained to [0,1] for the shrink comparator.

All initial development uses 899 windows from 31 fit files and seven conditions. The original source validation has 60 windows from 15 other files in three entire conditions absent from fit. These source groups have prior model-selection history. Intervals resample original files within these three fixed conditions after averaging origins and seeds within file. They do not estimate uncertainty over entirely new geometries.

## What changes when the centre is frozen

| Direct BIV comparison, three-seed mean | Full-window physical MSE ×10⁶ |
|---|---:|
| BIV unchanged | 124.154 |
| BIV with fitted constrained uniform shrink | 124.154 |
| Six coefficients, learned transition | 124.295 |
| Two coefficients, frozen BIV and kinematic transition | 124.188 |
| Two coefficients, frozen BIV and 7×7 linear dynamics | 123.987 |
| Two coefficients, frozen BIV and learned transition | **122.845** |

Seed 42 illustrates the reason for the six-parameter result. Refitting only the four original directions degrades BIV from 123.02 to 124.24. Adding the two learned-defect directions recovers 123.11. The six-parameter model averages −0.113% relative to unchanged BIV [−0.728%, 0.431%]. The two-parameter run freezes BIV exactly; it preserves the distinct six-parameter receipts and is a source-triggered independent follow-up. Relative to its matched two-parameter linear transition and kinematic alternatives, the two-parameter learned model gains 0.921% [0.588%, 1.167%] and 1.081% [0.728%, 1.289%]. The 7×7 linear convolution fits the same true transition targets and uses the same receptive field. Anchored correction reduces the negative utility cost of the complete prediction relative to v by 43.65% [31.71%, 65.37%] and increases positive utility by 18.30%.

In an additional seed-42 source condition test, we retrain BIV, the transition operator, the linear operator and the defect coefficients using just five of the seven original fit conditions. Re 11420 and 24204 are held out in their entirety. Their equal-condition MSEs are 190.399 for BIV, 190.111 for the anchored linear comparator and 188.037 for the learned anchored model (1.24% gain vs BIV). Dynamic MSE falls from 131.235 to 130.272. The previously fixed DiPred/strong-v/scale pipeline has historical exposure to these two conditions. This is a holdout for the new downstream learners. [Source seed/file pairs](utility_anchored_pairs.csv) · [Two-condition raw windows](utility_biv_5conditions_windows.csv.gz) · [Whole-horizon curves](utility_biv_mse_leads.png)

## What made the original spatial utility experiment change direction

A network initially predicted signed remaining-error projections onto four legal proposal directions (mean and fluctuations of both the wide correction and b−v), with separate coefficients per 5-frame by 4×4 spatial tile. It used the known complete Gram matrix to charge for joint correction energy. A true-future tile oracle reaches 59.819 ×10⁻⁶, but source selection retained zero added output for the deployable moment regressor. From the same 125.564 wide reference, the same-direction field-MSE head reached 124.969, an unrestricted same-input head 125.260, and a single fit-only shrink 125.054. The oracle therefore measures opportunity, not recovered conditional utility.

On adding the learned defect, the three-seed six-coefficient wide-centred model improves complete MSE by 1.157% [0.714%, 1.415%] relative to the fixed wide reference and reduces its negative correction cost by 65.75% [49.67%, 76.39%]. At seed42 the raw wide reference scores 125.564. Learned defect scores 123.933, local linear dynamics 125.034, zero-increment persistence 125.130, and constant-velocity kinematics 125.137. Retaining learned magnitude with persistence sign scores 124.842; retaining its sign with persistence magnitude scores 124.310. At seed42 the same-capacity spatial mixing head gives 123.963 and the signed projection estimator 124.654. The unrestricted dense supervised head reaches 122.752. Its matched three-seed kinematic comparison gives 122.885 against 125.133, a 1.796% gain [0.957%, 2.715%]. This confirms information in the defect can be used through ordinary supervision. It supplies no special advantage to the analytic utility decoder. [Joint spatial controls](utility_all_scores.csv) · [Dense replication](utility_dense_pairs.csv) · [Signed/magnitude ablations](utility_rebuttal_scores.csv)

## Observed-history utility warning

We tested whether legitimate 4→1 hindcast skill inside X forecasts the signed utility of the *additional* anchored update over BIV. The model compares two observed error ratios against the linear and kinematic transition models and also has four legal size/direction covariates and two interactions. Its same-capacity control replaces observed errors with disagreements among the same transition models on the issued trajectory. Both have the same 9 ridge coefficients, trained using actual residual alignment and energy over fit files. Regularization is selected by complete original fit-condition leave-one-out. File and condition IDs are used for splits/weighting only.

Three-seed complete source MSEs are 124.154 with the update suppressed, 122.845 fully on, 122.845 for fit-only global scaling, 122.781 for the disagreement proxy and 122.776 for measured hindcast skill. The incremental gain of observed skill against the proxy is 0.004% [−0.008%, 0.016%]. Risk suppression and improvement over BIV are distinct: the update’s own mean negative cost falls from 0.199 to 0.061 but the proxy also reaches 0.057, in units of 10⁻⁶. Skill keeps 95.5% of full-open positive gain, and the proxy keeps 94.8%. The full-update sign error is 25.0% with measured skill vs 22.8% with the proxy. Source evidence does not support an independent warning benefit from the measured hindcasts. On the separate five-condition refit, held-two MSEs are 188.037 fully on, 187.961 for forecast disagreement and 187.960 for measured skill. Adding the history error ratios again changes whole-window risk minimally. All file/seed outputs remain available. [Conditional gate pairs](utility_hindcast_pairs.csv) · [Fold check](utility_hindcast_foldproof_summary.csv) · [Ranking](utility_hindcast_sign_ranking.csv)

## Cost and issue path

The observed-only BIV entry was verified against cached inference on a real trajectory. Maximum physical forecast discrepancy is below 5.4×10⁻⁶. In one synchronized shared-A100 session, median X→point cost was 18.97 ms for BIV and 19.30 ms with the anchored defect; linear and kinematic controls were timed in the same session. Hardware load differs across timing sessions. The earlier matched wide-only and wide+defect medians were 56.62 and 56.81 ms in their shared session. [BIV timing runs](utility_biv_timing_raw.csv) · [Observed-only checks](utility_biv_issue_checks.json)

Run from this directory with the frozen parent cache locations configured. Source utility_env.sh resolves dependencies in a full repository or the project’s sparse study layout. The 600-MB local wide cache can be regenerated from the hash-verified parent inputs; its identities are versioned. Model weights, training histories, trajectory/seed scores, window-level harms and failures remain in this directory. Study receipts and effective compute are in UTILITY_IDENTITIES.json, UTILITY_EXPERIMENTS.jsonl and UTILITY_BUDGET.json. The full lane executed 31,353 optimizer updates across 19 iterative runs, including the small-sample checks and separate condition holdout. Two independent 7×7 linear transition fits each used 524,288 measured patches. The six-/two-coefficient and gate solves are recorded separately.

```bash
source utility_env.sh
python issue_basis.py fit source_selection
python utility_fit.py --e0
python utility_eval.py
python dynamics.py 42 43 44
python defect_fit.py
python defect_eval.py
python defect_replication.py 42 43 44
python global_utility.py 42 43 44
python utility_rebuttal.py
python biv_defect.py 42 43 44
python biv_anchored.py
python biv_condition_holdout.py
python hindcast_gate.py 42 43 44
python hindcast_holdout.py
python gate_verify.py
python utility_verify.py
python biv_issue.py --verify
python utility_figures.py
python consolidate_utility.py
python audit_utility.py
python biv_issue.py --observed past.npy --output forecast.npy --arm evolution --seed 42
```

The neural spatial utility branch is archived as a required mechanism, and the directly supervised learned path-defect operator advances to separate external checks. Direct-BIV calibration drift, inexpensive proxy competition and learner-level holdout exposure limit the attribution. These decisions apply to the present source data and to the tested forecasting paths.
