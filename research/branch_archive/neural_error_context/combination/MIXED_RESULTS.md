# Mixed-source point forecast combinations and independent mechanism checks

The source contains 31 original observed training files and 138 content-retained numerical files. The inner validation split contains 15 separate original-source and 30 numerical files. The mixed learnable controls receive identical source-side mass (50% each), equal mass per geometry within the numerical side, equal mass per physical file within geometry and equal weight per window in a file. Each numerical file has two sampled cadences. The resulting sample totals are 899 + 1104 training windows and 60 + 240 validation windows. Development results use the five already-open cohorts.

## Source comparisons

Full 20-frame physical MSE below is multiplied by 10⁶. The separate A-matched 12-member neural mixture uses the same eight source choices per update, lr schedule, AdamW decay, gradient cap, physical optimization target, number of updates, checkpoint grid and physical validation criterion as the mixed signed learned field. The history-spectral member S is exactly the same in every bank. The dense 12-member comparator has 133,104 trainable parameters and can use a different weight for each pixel, component, lead and expert. Its fixed forecast bank is a superset of the four centers seen by A.

| Candidate | Original validation | Numerical validation | Equal-side score |
| --- | ---: | ---: | ---: |
| A signed field, seed 42 | 143.66 | 1551.93 | 847.79 |
| A generic support, seed 42 | 147.12 | 1547.18 | 847.15 |
| A raw support, seed 42 | 146.80 | 1564.37 | 855.59 |
| A retrained X-only, seed 42 | 182.63 | 1652.94 | 917.79 |
| A retrained four-center convex mixture, seed 42 | 126.10 | 2088.90 | 1107.50 |
| Matched 12-member convex mixture, seed 42 | 128.20 | 1946.80 | 1037.50 |
| Matched 12-member convex mixture, seed 7 | 131.31 | 1924.99 | 1028.15 |
| Matched 12-member convex mixture, seed 109 | 129.57 | 1924.33 | 1026.95 |

A signed improves 18.3% against the seed-42 matched 12-member learner on its exact selected score while losing 12.1% on original validation. The signed vs generic source difference favors generic by 0.08%. The current evidence supports the value of allowing a free learned correction on numerical sources. Demonstrating a specific signed mechanism requires the generic comparison and transfer evidence. All three exact mixture seeds selected the last of 1500 updates; their last 450 updates reduced validation cost by about one percent, which bounds the matched-budget interpretation but does not establish optimization to convergence.

The independently source-selected normalized-variance twelve-member comparator has a different objective. Its three seed checkpoints use the anchored learner's 1800 updates, 12 windows per update, historical fluctuation normalization and dimensionless source-selection rule. It retained 123.0 on original validation and scored 5472.8, 1811.0, 366.3, 578.7 on numerical controlled cylinder, cylinder, foil and FSI respectively for seed 42. For comparison, the source-fitted eleven-member physical-MSE dense combination achieved 5012.5, 1586.1, 400.2 and 740.5. The corresponding S alone scored 6443.9, 2395.6, 380.6 and 954.2. These contrasts show why a candidate must beat a newly retrained ordinary combination on each claimed target.

The fully trained external reference heads used by the final independent score are hashed in `exact_replicated_scored.json`. Earlier live reads of the external blend head occurred before its 1500th update and are superseded. All raw results in `exact_replicated_*` enforce terminal-budget receipts. For the strict budget model, `exact12_multi_<seed>_lock.json` stores own weights, source cache identities, selection and run time.

## Old development and scope of mechanism evidence

On the first previously opened real cohort, the signed A field, seed-42 exact neural mixture and S achieved respectively 693.3/735.2/691.1 on controlled cylinder, 934.7/922.6/941.4 on cylinder and 188.2/196.5/224.6 on FSI. The alternative historical-variance normalized 12-member mixture reached 726.8/978.4/180.6. The exact12 seed-109 FSI score was 179.4. On the old foil cohort A gave 19.6, S gave 15.3 and exact12s ranged from 17.8 to 40.5. None of those opened cohorts alone supports general superiority across all settings. The aggregate tables retain rates, raw per-file and per-lead losses, and paired intervals from sampling physical files.

The pointwise convex hull of the 12 scalar component forecasts gives a realizability check for every mixture with independent pixel/component/lead weights. A frozen projection of A's output back to this interval raised the numerical-source validation MSE by 3.95% for controlled cylinder, 13.31% for cylinder and 7.01% for FSI. It reduced MSE by 0.30% on numerical foil and by 2.19% on the original inner holdout. On the first previously used real cohort it reduced MSE by 0.77%/1.92%/1.50% in controlled/cylinder/FSI order. The wider interval helped distinguish useful numerical-source excursions from simply failing to train the tested convex heads. The target-assisted best forecast inside the interval is a diagnostic lower bound; it cannot be issued.

For the other projected operator, the equal-rank smooth subspace refuter received the same 46 features, nine output directions, labeled samples, 1500 updates, source split and objective. The mixed physical validation criterion was 1042.43 for the fixed smooth basis, 1047.59 for the proposed dynamical history-expert span, 1060.19 for the raw-q direction and 1071.66 for the parallel-only arm. The history-oriented decomposition beat the smooth basis by 1.4% and 3.4% on the first old controlled-cylinder and cylinder domains, while the smooth basis beat it by 1.9% on the first old FSI domain. This refutes uniqueness of the learned history span as an explanation for the small average source improvement. Its value can be localized to a subset of targets with appropriate controls.

## Inference and cost

The original and mixed 6/11/12-member trees, empirical estimators, actual temporal pseudo-feedback, matched dense CNN, spectral S and all baselines share a single twelve-member construction per sample through `FastCombination` in `fast_issue.py`. The source parity checks report zero maximum difference against independently issued fields. The strict objective and the earlier normalized dense head can be issued together through `ExactFast((42,), (42,))` in `exact_budget.py`. The model dictionary adds `exact12_42`. All calls take physical `(x,b,v)` from a single native trajectory. `SmoothIssue('multi',42)` in `smooth_refuter.py` is the independent projected-basis falsifier.

The separate mixed-source batch-one latency suite ran under concurrent A100 training. Median end-to-end latency was 114.8 ms for S, 131.0 ms for the 11-member dense, 146.2 ms for the 12-member dense and 185.6 ms for the 12-member boosted stack. This represents runtime under that contention, not idle-device deployment latency. These are point forecast results. Code and data stayed within the authorized source and opened cohorts until the explicit first-confirmation review.
