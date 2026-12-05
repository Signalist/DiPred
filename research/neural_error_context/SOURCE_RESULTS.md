# What the simulation-source experiment establishes

All values below are physical velocity MSE averaged across the 20 forecast frames, multiplied by one million. A file contributes equally within its domain. The original selection comprises 60 windows from 15 files. The simulation selection comprises 240 windows from 30 files at two cadences. Its four geometry means receive equal weight. None of these rows is an independent external confirmation.

| Issued model | Original validation | Simulation validation |
|---|---:|---:|
| Direct reference with the released BIV head, q | 123.02 | 4168.27 |
| Learned spectral forecast from the observed history, S | 180.60 | 2543.57 |
| Empirical inverse-error weighting | 250.34 | 3940.57 |
| Twelve-candidate neural convex mixing, A-matched physical training loss | 128.20 | 1946.80 |
| A with a local four-field convex mixture and no free field | 126.10 | 2088.90 |
| A without the backbone, refitted | 182.63 | 1652.94 |
| Ordinary full-field head regressing the remaining error of S, with q input | 163.16 | 1695.16 |
| A with raw history in the proxy context pathway | 146.80 | 1564.37 |
| Generic residual head with the same signed support | 147.12 | 1547.18 |
| A with signed observed proxy errors | 143.66 | 1551.93 |

The mixed-source field uses a single real DiPred forecast, its frozen directly corrected field, history forecasts and the realized errors of cheap forecasts inside the observed prefix. It can issue a learned signed spatial increment outside the fixed candidate library. Supervision is the actual future field. The raw control masks signed support in the *additional* context pathway. Both controls still inherit the legal error processing of the frozen history experts.

Opening the backbone pathway improves MSE relative to its same-architecture X-only refit by 21.34% and 6.11% in the two source validations at seed 42. The corresponding seed-7 improvements are 21.30% and 6.58%. Using signed context instead of raw history at seed 42 accounts for 2.14% and 0.80%. When contrasting the complete model with an exact-budget twelve-member combination, it loses 12.1% on the original domain and improves 20.3% on the numerical source. This tradeoff persists in the absolute physical scores. The generic neural head with the same support matches the signed field on joint source risk (847.15 versus 847.79). Source evidence supports extra field capacity more strongly than the specific attention mechanism.

The original-only signed neural head placed 89.6% of its mixture weight on q on original validation and 96.2% on simulation validation. Its simulation validation MSE was roughly 4112. Adding genuine, content-distinct numerical training data reduced the mixed model's q weight to 25.7% and 18.0% respectively. Original source selection alone could not reveal this reversal.

The independently audited frequency projection isolates the part of q−S outside eight local history directions. On the original source it accounts for 36.8% of the energy of q−S. The local, lead-specific positive scalar selected by future truth gives a 10.2% diagnostic improvement over S along this component. In the used real controlled cylinder, foil and FSI sets this upper bound is 7.2%, 0.85% and 1.61%, respectively. The fixed smooth spatial subspace supplied by the rebuttal role matched the learned-library projection's source point risk. No evidence here isolates that specific subspace as the cause.

The original-source C route improved the short-horizon law on some already-open FSI panels and lost to simple support weighting for the complete trajectory. A same-source readout of the internal decoder-half contrast improved an X-based head but failed to improve a head that already received the strong issued q. The separate raw tables preserve the failed branches.

The additional simulation examples come from the authorized numerical archive. Content matching checks 5 distinct identical full physical frames per earlier file, combining rates and origins before assigning independence. All 138 proposed simulation training files and 30 validation files passed this check. This criterion does not establish absence from proprietary upstream pretraining. The primary comparison is a frozen 20-to-20 issue with four native denoising evaluations; no current result covers a 200-frame rollout.

[Source side-by-side tables](sim_validation_absolute.csv) · [Original validation](source_selection_absolute.csv) · [A and matched controls](signed/mixed_source/priority_freeze.json) · [Exact-budget combination](combination/exact12_multi_42_lock.json) · [Geometry diagnostic](innovation_paired_opportunity.csv) · [Data registration](reservation.json)
