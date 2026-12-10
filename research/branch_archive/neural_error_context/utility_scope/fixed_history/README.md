# Fixed history-only comparison

The physical inference class reads only the 20 observed frames and emits 20 future velocity fields. Run these commands from this directory.

```bash
source ../controls/controls_env.sh
python predict.py observations.npy corrected.npy
```

For the shared field registry, call `FixedHistory(seed=42).from_bank(x,bank)`. It extracts only X, T and S. Calling `FixedHistory()(x)` constructs all three from X without constructing DiPred. Both accept CUDA float32 physical tensors. With `details=True` either call returns the complete forecast, frozen affine center and additive update. Input-shape checks, source identities and experiment specifications are in `PROTOCOL.md` and `input_checks.json`.

## Source results

The center has 19,854 trainable parameters and used 1,200 source updates of 12 windows each. The complete seven-field center uses the same architecture, fit scale table, sampling identities, optimizer, clipping, LR schedule and inner selection protocol. Center weights were frozen before the second stage. Three heads of 13,832 parameters each were independently optimized with 1,200 updates each. All three used the same frozen center. The second-stage fixed-center training units are the file-weighted MSE of that bank's own center in each fit domain; corresponding validation-domain center values served as inner criterion denominators. The exact scale tables are archived. Only `fit/sim_fit` were used for gradients. Validation used `source_selection/sim_validation`.

| Frozen bank and refinement | Source physical MSE ×10⁶ |
|---|---:|
| History-only affine | 883.049 |
| History-only, signed heads seeds 7 / 42 / 109 | 863.489 / 863.424 / 863.545 |
| Complete affine | 770.764 |
| Complete, signed heads seeds 7 / 42 / 109 | 746.476 / 747.426 / 747.938 |

For seed 42, the history-only update reduced its own center error by 2.22% and the complete update reduced its own center error by 3.03%. Of the 116.00×10⁻⁶ absolute gap between the two final forecasts, 112.29×10⁻⁶ already separated their frozen centers. Full performed best in four of five individual source domains; the numerical foil gave 360.40 for history and 362.86 for full. Across three head initializations the sample standard deviations of the pooled score were 0.060 and 0.742 ×10⁻⁶ for history and full. These capture head optimization, not uncertainty over independently refitted centers or new physical files. The reports also contain across-file variance, variance of the issued field across heads, increment energy, and raw full-20-lead physical errors.

Both historical branches reproduce their own center exactly at initialization and received nonzero internal gradients after one update. The counterfactual test put NaNs into all four excluded slots of the complete forecast bank, leaving the history-only predictions bit-identical. Physical- and bank-entry outputs were identical on both natural source-batch checks. Changing every other sample in a batch of the same shape kept the inspected sample unchanged. Regrouping the cached numerical samples from the original batch of four into eight produced a maximum difference of 4.27×10⁻⁴ in the upstream history fields and 2.18×10⁻⁴ in the final history field on that check. Scoring and head-to-head comparisons use the shared frozen bank so batch regrouping cannot change its inputs across arms.

The complete source benchmark and all pointwise validation checks predate the convection review. The X-only deployment retains the same eight output coordinates as the full head. Because history replaces B with T, pairs of its candidate defect directions coincide. This matters for attributing a difference specifically to native information; the control tests the entire X-only replacement.

```bash
source ../controls/controls_env.sh
python fit_history.py center
python fit_history.py branch --seeds 42 7 109
python evaluate_history.py
python convection_review.py
```
