# Spatial signed error correction on previously issued forecasts

The source-selected signed head reached the aggregate source selection criterion -0.420341, compared with -0.416609 for the same architecture trained without the image. This corresponds to 0.372% lower geometric source criterion after converting out of log space. The ordinary neural no-update reference trained for 900 steps. Its original source and training budget differ from the six matched 1,200-step spatial models. The controls with removed, magnitude-only and displaced images directly test the incremental representation.

The tables give full-window physical MSE reductions against each reference in percent, using equal original-file weights within each domain. Positive values favor spatial signed. No pixels, patches, seeds or window starts are counted as independent trajectories. All domains here have been used for development.

## Source selection

| Role | Domain | Files | Frozen affine | No image | Magnitude image | Ridge | Plain neural |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sim_validation | numerical_controlled_cylinder | 6 | -0.11 | -0.06 | -0.08 | -1.59 | -12.71 |
| sim_validation | numerical_cylinder | 8 | 1.82 | -0.16 | -0.24 | 0.53 | -20.96 |
| sim_validation | numerical_foil | 10 | 1.54 | 0.77 | 0.61 | -3.54 | -0.15 |
| sim_validation | numerical_fsi | 6 | -0.66 | 0.93 | 0.26 | -1.50 | -5.68 |
| source_selection | source | 15 | -0.22 | -0.05 | -0.06 | -1.17 | 9.08 |
| valid | rayleigh_benard | 10 | 3.80 | 1.84 | 1.16 | 0.42 | 20.23 |
| valid | shear_flow | 8 | 8.75 | -0.45 | -0.45 | 14.82 | 17.03 |

## Previously opened shear, convection and laboratory records

| Role | Domain | Files | Frozen affine | No image | Magnitude image | Ridge | Plain neural |
| --- | --- | --- | --- | --- | --- | --- | --- |
| convection | numerical_rayleigh_benard | 10 | 1.33 | 0.00 | 0.76 | -3.08 | 19.63 |
| seoul | real_seoul_cylinder | 1 | -1.38 | -1.59 | -0.79 | 6.59 | 6.91 |
| well_confirmation | numerical_periodic_shear | 6 | -0.51 | -0.56 | -1.47 | 1.88 | 19.39 |
| well_replication | numerical_periodic_shear | 5 | -32.94 | -0.83 | 1.14 | -31.53 | 34.06 |

## Previously used RealPDE releases

| Role | Domain | Files | Frozen affine | No image | Magnitude image | Ridge | Plain neural |
| --- | --- | --- | --- | --- | --- | --- | --- |
| confirmation | numerical_controlled_cylinder | 1 | -0.07 | 0.10 | -0.14 | -1.62 | -14.07 |
| confirmation | numerical_cylinder | 11 | 1.37 | -0.02 | 0.22 | -3.21 | -19.36 |
| confirmation | numerical_foil | 15 | 1.38 | 1.00 | 0.68 | -3.28 | -0.30 |
| confirmation | numerical_fsi | 8 | -1.75 | 0.11 | 0.27 | -4.15 | -5.53 |
| confirmation | real_controlled_cylinder | 1 | -3.80 | -1.59 | -2.01 | -5.52 | 2.02 |
| confirmation | real_foil | 14 | -1.45 | -0.56 | -1.81 | -4.89 | 75.12 |
| confirmation | real_fsi | 8 | -4.78 | 0.38 | -1.55 | -10.58 | -20.81 |
| replication | numerical_cylinder | 10 | 1.32 | -0.19 | 0.16 | -0.27 | -18.65 |
| replication | numerical_foil | 12 | 1.55 | 0.96 | 0.71 | -3.82 | -0.73 |
| replication | numerical_fsi | 8 | -0.86 | 0.91 | 0.56 | -1.14 | -4.43 |
| replication | real_foil | 12 | -1.37 | -0.74 | -2.11 | -6.78 | 80.27 |
| replication | real_fsi | 8 | -3.92 | 0.61 | -0.36 | -6.05 | -11.33 |

The two RealPDE releases share modality and facility histories with earlier studies. Full-frame content screening removes one original in the first release. Prior-corrector or other-project use persists in both cohorts. These tables measure transfer within a used benchmark.

## Window mean and dynamics

The signed image has its clearest source gain on expanded convection validation. The additive decomposition below measures physical window-mean and dynamic MSE changes, expressed in percentage points of the no-image full-window MSE. First and last-five columns use the corresponding lead-specific reference denominator.

| Role | Domain | Full gain (%) | Mean (pp) | Dynamic (pp) | First (%) | Last five (%) |
| --- | --- | --- | --- | --- | --- | --- |
| convection | numerical_rayleigh_benard | 0.00 | 0.59 | -0.58 | -2.48 | 0.78 |
| seoul | real_seoul_cylinder | -1.59 | -0.55 | -1.04 | 12.89 | -1.56 |
| source_selection | source | -0.05 | 0.05 | -0.10 | -1.32 | 0.17 |
| valid | rayleigh_benard | 1.84 | 2.07 | -0.22 | -0.89 | 2.02 |
| valid | shear_flow | -0.45 | -0.90 | 0.45 | 20.30 | -0.68 |
| well_confirmation | numerical_periodic_shear | -0.56 | -0.24 | -0.33 | 24.99 | -1.20 |
| well_replication | numerical_periodic_shear | -0.83 | 1.28 | -2.11 | 22.11 | -3.44 |

`decomposition_base1200.csv` retains signed error, lag, energy and fluctuation diagnostics for all groups. `exploratory_native_strata_base1200.csv` classifies original files using measured native versus history-affine skill after scoring. This grouping uses true errors and is available only for explanation.

## Additional source seeds and training duration

The supplementary tables use stored validation receipts, separately from the seed-42 field replay. Each row requires a complete training curve and agreement between its selected criterion and the per-file saved predictions. Positive values below denote a lower aggregate source criterion on its ratio scale.

| Seed | Updates | No image (%) | Magnitude (%) | Drift (%) |
| --- | --- | --- | --- | --- |
| 7.00 | 1200.00 | 0.28 | 0.28 | 0.18 |
| 7.00 | 2400.00 | 0.40 | — | — |
| 42.00 | 1200.00 | 0.37 | 0.19 | 0.20 |
| 42.00 | 2400.00 | 1.22 | 1.28 | 0.25 |
| 109.00 | 1200.00 | 0.58 | 0.57 | 0.12 |
| 109.00 | 2400.00 | 0.88 | — | — |

The 2,400-step signed checkpoint sits on the evaluation boundary. The repeated seeds support a small aggregate source effect. Domain signs and dynamic quality vary. Large gains versus native or complete history replacement do not isolate the signed image. These development comparisons provide no independent claim that the physical-frame residual dynamics improve under transfer.

## Reproduction, coverage and remaining evidence

The replay covered 16 prior roles, 1,498 windows and all 20 leads per eligible model. All 1,498 windows and all archived cross-checks use matched original-file, origin and cadence keys. Native or SimpleRes baselines were always computed or read on the same physical x/b/y identity. Independent source training receipts agreed across 18 arm–role tables. The maximum per-window relative error was 4.51e-05. `archived_replay_base1200.csv` records 67 same-window comparisons to retained prior outputs, including 4 outside the fixed 3×10⁻⁵ peak-scaled numerical check (direction_signed). The independently recomputed results and their discrepancies are retained. The signed-energy reference in this replay is the frozen affine field.

The original file memberships and any omitted content are in `content_base1200.csv`; `file_scores_base1200.csv.gz` and the per-role identity/lead tables provide the raw replication level. `lead_scores_base1200.csv.gz` supplies each source and development curve, including roles where plots were omitted for size. The 5:2 PNGs plot every measured lead. `PROTOCOL.md` gives commands, batching, the previous-use boundary and exact controls. The newly registered NTNU wave-channel and MeshGraphNets wake datasets remain outside this evaluation.

For both old RealPDE releases, the sensitivity excluding documented earlier Corrector evaluation/training retained 45 and 42 original files. Ridge had lower mean MSE in 10 of 11 available domain/role pairs after these exclusions. Adjacent prior fitting and other evaluations remain documented. `prior_corrector_sensitivity.csv` preserves the individual comparison results.

On the shared A100, a warm batch-one replay from the seven issued fields took median 310.1 ms for signed, 1.4 ms for the exactly equivalent prezeroed no-image path, and 2.3 ms for persistence backcasting. Generating the shared seven-field library from already available x/b/v took 116.9 ms. These are six GPU event measurements per path under concurrent workloads, separate from the frozen DiPred call. `postissue_cost.csv` records all timings.
