# Local residual directions around a frozen six-expert forecast

A truth-informed coefficient can improve forecasts using the component of a DiPred-dependent update left after local historical extrapolations are projected out. The deployable readout failed to extract that benefit on four previously opened external panels. A single source-fitted coefficient of **+0.978** explained almost all of the source gain. The target-side optimum for a single constant was +0.237, +0.073, −0.003 and +0.001 on the two shear panels, Seoul and convection. These four coefficients use future truth and were never used to issue forecasts.

## What was trained

FFORMA6 stayed fixed. Each group contained both velocity components, five forecast frames and an 8×8 spatial tile (640 entries, 128 groups per window). For each group the previous four observed-history directions span the differences between fixed-history, empirical, anchor T, level AR and FFORMA6. A rank-one native-dependent candidate starts from fixed-full minus fixed-history. Removing its component along the four history predictors uses only the Gram matrix of issued fields. The matched rank-one historical candidate starts from increment AR minus FFORMA6. A circular shift by half of each spatial axis and a ten-lead circular temporal shift of the actual native-dependent candidate provide mismatched-field controls. Both were projected again on the original local history span.

The four native-dependent directions are full minus fixed-history, B minus T, A minus X and Q minus S. The matched four historical directions are increment AR, H, S and drift, each differenced from FFORMA6. We also scored learning weights for the original four-direction history span, with and without a further projected update. The same 6,193-parameter coefficient network is shared over directions and blocks. The legal raw representation summarizes the observed and issued fields; power adds the magnitude and squared alignment of two observed five-frame forecast backtests and signed adds their orientation. No true forecast-window error enters these features.

Nineteen fitted heads used 1,200 updates each (22,800 total updates, 273,600 sampled windows). Gradient data came from the 31 original-source and 138 simulation-source files with the existing equal source/domain/file sampling. Selection used the 15 original and 30 numerical validation files, normalized to source-validation FFORMA risk. Principal rank-one signed and power fits and the extra-history signed control repeat across seeds 7, 42 and 109. The action is bounded to ±1 per direction. Initialization gave exactly zero additional correction, and hidden layers received nonzero gradients after the first optimizer update. Orthogonalization, local reassembly, risk from Gram statistics and history-only inference were checked against complete physical tensors. On real samples the Gram risk matched explicit physical MSE within 1.9×10⁻¹². History-only physical and shared-registry outputs were elementwise identical on the matched batch check.

## Source and transferred prediction

Percentages are reductions in complete 20-frame physical MSE relative to FFORMA6. Positive favors the candidate. The simulation validation column averages absolute risks within domain/file before forming its ratio.

| Predictor | Original validation | Simulation validation | Shear 1 | Shear 2 | Seoul | Convection |
|---|---:|---:|---:|---:|---:|---:|
| Original four histories, learned weights | +19.47 | +35.25 | −5.20 | −7.69 | +18.92 | −14.62 |
| One native-dependent direction, globally fitted weight | +12.11 | +3.72 | −1.93 | −29.59 | −14.93 | −9.25 |
| One native-dependent direction, local signed features | +12.08 | +3.77 | −1.57 | −26.03 | −15.27 | −9.26 |
| One extra history direction, local signed features | +0.04 | +0.19 | +0.42 | −0.00 | −0.36 | +0.06 |
| Four native-dependent directions, local signed features | +12.01 | +3.18 | −2.10 | −14.63 | −2.25 | −4.67 |
| Four extra history directions, local signed features | +0.10 | +0.38 | −0.22 | −0.91 | −0.27 | +0.02 |

The native rank-one raw/power/signed fits gave +12.09/+12.08/+12.08% on original validation and +3.74/+3.77/+3.77% on simulation validation. The source-trained fixed global weight already gave +12.11%/+3.72%. Adding signed backtest evidence to power failed to establish material source-independent utility. All three signed seeds lost on every external panel. Their losses ranged from 1.50–1.58% in shear 1, 25.77–26.03% in shear 2, 15.12–15.27% in Seoul and 9.06–9.26% in convection.

The seed-42 native rank-one correction increased de-meaned dynamic MSE by 1.90%, 25.25%, 21.36% and 5.83% on those four panels. Applying the same update on top of the trained four-history prediction also worsened all four relative to that stronger base. Absolute physical risk, all 20 frame values, first and last segments, lag-one/four increment errors, dot products and energies are preserved per window and file. The externally scored samples comprise six files per shear panel, one Seoul trajectory, and ten convection files; the earlier shear review identified a near-repeated velocity pair in the second panel. These are development results with prior use. Seoul's eight windows are not independently sampled facilities.

## Independent geometric opportunity

The oracle selects coefficients using future truth. For rank one the exact bounded optimum per group is clip(dot/energy, −1, 1). Rank-four upper bounds use four unconstrained least-squares coefficients and the preregistered relative eigenvalue cutoff. Use same-rank columns when comparing capacity.

| Within-block oracle reduction vs FFORMA6 | Shear 1 | Shear 2 | Seoul | Convection |
|---|---:|---:|---:|---:|
| Actual native, one bounded direction | 2.67 | 4.49 | 3.83 | 3.80 |
| Extra history, one bounded direction | 2.30 | 5.88 | 2.57 | 4.52 |
| Spatially shifted native, one bounded direction | 3.01 | 3.90 | 2.00 | 2.40 |
| Temporally shifted native, one bounded direction | 1.11 | 2.70 | 2.89 | 3.21 |
| Four native directions, unrestricted ceiling | 18.71 | 12.77 | 10.26 | 11.37 |
| Four extra history directions, unrestricted ceiling | 28.76 | 20.22 | 8.92 | 11.73 |

The local native rank-one oracle exceeded the matched extra-history oracle in two panels, and was smaller than even its spatially shifted control on shear 1. A large absolute number of tile coefficients can create attainable gains for ordinary or misaligned fields. It does not establish a specific physical relationship.

Changing both coefficient scope and historical projection scope affects what remains unique. When the historical projection was held at whole-window scope, moving from one full-window oracle coefficient to local oracle coefficients raised native attainable gains from 3.19→6.39%, 0.45→10.93%, 0.16→11.84% and 0.32→8.10%. Allowing the four history predictors their own per-block projection reduced those local values to the 2.67/4.49/3.83/3.80% above. The difference is additional geometry that history predictors already explain when given the same locality.

In original source validation only 1.0% of the local oracle improvement required a negative coefficient; numerical source conditions showed more variation. The corresponding external shares were 29.6%, 36.0%, 53.9% and 48.1%. Wrong signs accounted for roughly 60%, 49%, 80% and 83% of the gap between the neural readout and its own bounded local oracle. Correct-sign amplitude errors also contributed. A direction can exist while its useful sign and scale change sharply by regime.

## Research decision and implementation

Archive this coefficient-transfer mechanism for deployment across these four systems. The source-trained features and ordinary global activation cannot identify when local projection changes sign or should be suppressed externally. The surviving local geometric opportunity is modest, comparable to matched historical opportunities, and not a demonstrated mechanism for out-of-source correction. A future test requires a legally observable signal that predicts the sign change against a strong history direction; another seed or a smaller patch by itself would not address the evidence.

The inference API accepts one frozen physical x,b,v issue. History-only matched controls have an independent X-only entry. The scalar heads are inexpensive relative to constructing all frozen expert fields. On a shared A100 the measured batch-one median of the reference implementation was about 355 ms for the full native-direction correction after x,b,v were available, and 251 ms for the standalone extra-history implementation. Timing components were measured in separate passes under load and are not additive. Neither API runs additional DiPred denoising steps.
