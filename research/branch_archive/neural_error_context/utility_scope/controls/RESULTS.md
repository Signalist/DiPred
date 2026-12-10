# Seven-field combination controls and independent review

The seven original forecast identities are A (mixed signed neural field), X (its X-only refit), T (the separately fitted X-only anchor), B (signed band processing of A), G (matched generic field), S (spectral history) and Q (BIV). All seven come from the same observed 20 frames, at most one frozen native four-denoising-step issue and the issued direct prediction. Every deployed stack forecasts the complete next 20 frames, including both velocity components. No teacher labels, target feedback or condition identifiers enter the stacks.

## Source evidence

The source fit comprised 899 windows from 31 real files and 1,104 windows from 138 numerical files. Validation used 60 windows from 15 real files and 240 windows from 30 numerical files. Each source received half the training mass, with equal mass per domain, file and then origin. The main stack objective uses a fixed .02 physical unit. The following values are file-balanced full-window physical MSE multiplied by one million. The weighting is the mean of the two source averages after averaging domains within each source.

| Forecast | Fit | Validation |
|---|---:|---:|
| A | 711.06 | 847.79 |
| B, strongest single field under this aggregation | 692.99 | 825.82 |
| Uniform seven | 778.57 | 903.15 |
| Best single candidate chosen with future truth for each window, diagnostic | 671.58 | 804.90 |
| Fitted global convex mixture | 673.11 | 801.30 |
| Activity/persistence-only global gate | 663.91 | 796.01 |
| Spatial convex stack, seed 42 | 656.84 | 787.62 |
| DCT-band convex stack, seed 42 | 659.14 | 787.96 |
| Spatial affine stack, seed 42 | 625.64 | 759.08 |

The global optimizer assigned 0.1660 to X, 0.5560 to B and 0.2780 to G. The gate used only summaries of the observed prefix to select its weights. The spatial stack allowed component-, lead- and pixel-dependent mixing. The DCT stack mixed the experts independently within four frequency bands of each local 8×8 block. The affine stack kept the exact spatial architecture and allowed weights down to −0.5 with their sum fixed at one. For seeds 7, 42 and 109, spatial convex validation MSE was 786.13 / 787.62 / 787.99, DCT convex was 788.12 / 787.96 / 785.80, and spatial affine was 764.06 / 759.08 / 763.08. All seeds used the same frozen seed-42 expert bank.

## Matched budget

The independently developed dynamics field uses a different scale in its objective and a domain-normalized checkpoint criterion. We repeated the affine fit with exactly its 6+6 examples per step, domain scales, optimizer, learning rates, gradient clip, seed, and source selection protocol. At 1,200 updates the field achieved 760.44 and affine achieved 770.76. At 2,400 updates the corresponding values were 754.49 and 765.16. Affine was selected at steps 1,200 and 2,250. Domain-normalized matched training leaves a 1.34% and 1.39% pooled advantage for the field; the fixed-scale affine model still merits comparison as a practical point predictor. Source-only curves for the spatial models often continued improving near the cap. Convergence beyond these budgets is unresolved.

The independent global fit uses the exact file/source-weighted physical residual Gram matrix. Learned controls used 18,000 fixed-scale updates and 3,600 matched-scale updates, or 187,200 sampled training windows with replacement. The source selection procedure compared checkpoints every 150 updates. Files used to fit base experts were reused for meta-training; this retrospective stack has no out-of-fold base forecasts. Validation files were excluded from gradient updates, but these established source splits were previously used to select base checkpoints. Fit and validation both prefer B to A and the affine stack to the convex stack. This ranking consistency does not quantify what a fully cross-fitted expert bank would achieve.

## Already-used external data

The field below is the separately implemented dynamics field, seed 42. Values are percent MSE improvements over the independently implemented affine model trained under the same objective and budget. Negative numbers favor the ordinary affine model. File-block bootstrap intervals and separate cadence comparisons are in the accompanying tables. The first panel retained 58 unique files and the second 50; each file contributed both cadences and three starting points per cadence. Several strata have few independent files. The two controlled cylinder strata in the first panel have just one file each. Their signs are descriptive.

| Domain | First, 1,200 | Second, 1,200 | First, 2,400 | Second, 2,400 |
|---|---:|---:|---:|---:|
| Numerical cylinder | −4.94% | −2.37% | −8.18% | −4.96% |
| Numerical foil | +6.13% | +5.97% | +4.79% | +4.37% |
| Numerical FSI | +1.90% | +1.71% | +0.96% | +0.45% |
| Real foil | +13.41% | +15.93% | +16.03% | +18.27% |
| Real FSI | +0.47% | +3.60% | +1.04% | +4.71% |

At 1,200 steps, the two numerical foil panels also gave +4.71% / +5.12% in temporal fluctuation MSE relative to matched affine; measured foil gave +8.63% / +11.37%. On numerical cylinder affine beat the field in full-window MSE and temporal fluctuation MSE at both cadences. At 2,400 steps numerical FSI's file-paired intervals against affine span zero in both panels. On measured FSI the old history-only anchor T achieved 259.33 and 279.38 versus the 1,200-step field's 272.60 and 283.31. These comparisons preclude a general benefit across flow types.

## Independent attribution check

The large relative reduction against affine on measured foil shrinks when compared to cheaper existing forecast combinations. Against the historical six-member FFORMA, full-window MSE changed by +0.27% on the first panel (95% file interval −1.25% to +2.17%) and +2.47% on the second (−0.76% to +7.11%). Against the six-member stack the corresponding changes were +0.67% (−1.18% to +2.53%) and +1.87% (−1.13% to +6.39%). The retrospective numerical foil result survives the historical weighted twelve-member competitor, at +3.09% (+1.99% to +4.02%) and +2.37% (+1.26% to +4.14%). The earlier models use their own source-fitted weights; none were selected per target file. Multiple comparisons here are exploratory.

The power-feature retrain masks signed alignment evidence while preserving deployable signed local action directions. On numerical foil, full versus power changed MSE by +0.05% and +0.03%; both intervals include zero. On measured foil, changes were −0.16% and +0.26%. Directional changes in the field can be useful, but these experiments cannot attribute the foil advantage to identification of directional error utility from signed features. The measured-foil results also do not demonstrate a material advance over the strongest previously available cheap combination. We retain a bounded numerical-foil result and reject a cross-domain signed-mechanism claim on this evidence. Fresh external cohorts remain the responsibility of a separate registration.

## Reproduction and cost

Source controls can be restored on CUDA through one shared interface.

```python
from deployed import AllControls
from fields import Fields

forecasts = Fields()(x, b, v)
controls = AllControls()
predictions = controls.from_fields(x, forecasts)
```

The field builder accepts physical tensors of shape batch × 2 × 20 × 32 × 64. One physical array per output uses the same shape. For a single-call version, use `AllControls()(x,b,v)`. All seven stack outputs for seed 42 were re-issued on a source-validation window and matched archived MSE within 4.1×10⁻¹⁰. On the shared A100, batch-one median times measured after materializing b,v were 100.0 ms for the common bank, 0.31 ms for the global mixture, 0.87 ms for the activity gate, 0.62 ms for spatial, 9.41 ms for DCT-band, and 0.66 ms for the affine head including stacking the issued arrays. Hardware sharing affects latency. The bank dominates the cost. The learned gate, spatial/affine heads and band head have 3,703, 19,854 and 4,039 parameters respectively.

```bash
source controls_env.sh
python seven_bank.py fit sim_fit source_selection sim_validation
python train_controls.py global
python train_controls.py activity
for seed in 7 42 109; do
    python train_controls.py spatial --seed "$seed"
    python train_controls.py band --seed "$seed"
    python affine_stack.py --seed "$seed"
done
python score_all.py --freeze --replicate-affine source_selection sim_validation
python score_all.py --replicate-affine fit sim_fit confirmation replication confirm reserve foil settings paired
python matched_affine.py --steps 1200
python matched_affine.py --steps 2400
python score_matched.py --freeze source_selection sim_validation
python score_matched.py confirmation replication
python budget_review.py
python compare_dynamics.py
python earlier_competitors.py
python audit_controls.py summary
python source_consistency.py
python verify_deployed.py
```

The source cache receipts pin data, base weights and code. The lock manifests pin the source-selected output heads. Large regenerable source arrays are local caches. The repository retains individual 20-lead physical errors, window/file measurements, bootstrap contrasts, training curves, selected checkpoints and the old five-panel subdivision. The native-sampler budget is unchanged for deployment.
