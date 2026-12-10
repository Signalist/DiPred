# Forward-path plausibility as a physical correction direction

The power-matched critic ranked the actual future above the predicted center on 97–100% of held source examples after domain/file weighting. Following its derivative with a separately trained, legal coefficient gave **-0.001% [-0.036, +0.061]** on the registered full-20-frame source score. Local ranking around the center produced **+0.030% [+0.006, +0.086]** versus the center but **-0.047% [-0.235, +0.038]** versus the direction from its ordinary temporal differences. Neither energy-gradient model beat the matched direct controls. Archive this point-prediction route at the screened budget.

## Comparison on real future fields

Physical MSE ×10⁶ over 20 frames. Equal original-file weights are used within each domain, and each source population averages its domains. The selection score divides each domain risk by its FFORMA6 risk, averages inside each population and takes the geometric mean across populations. Lower is better. File-clustered intervals use 5000 paired resamples.

| Issued prediction | Original | Numerical | Expanded | Source score |
|---|---:|---:|---:|---:|
| Frozen native | 130.54 | 4294.20 | 13898.69 | 1.415382 |
| Frozen seven-field affine center | 125.73 | 1496.35 | 9308.80 | 0.672325 |
| Hard-negative score gradient | 125.69 | 1497.33 | 9299.85 | 0.672333 |
| Actual-negative-only score gradient | 125.66 | 1497.74 | 9278.56 | 0.672075 |
| Hard-negative gradient, observed-variance metric | 125.71 | 1497.53 | 9302.72 | 0.672442 |
| Local paired score gradient | 125.80 | 1495.43 | 9306.58 | 0.672122 |
| Local paired gradient, observed-variance metric | 125.82 | 1495.30 | 9306.80 | 0.672086 |
| Same-trunk direct MSE head, ordinary output | 125.89 | 1496.51 | 9294.81 | 0.670629 |
| Same-trunk direct direction + matched coefficient | 125.76 | 1495.57 | 9303.53 | 0.671944 |
| Temporal first difference + coefficient | 125.86 | 1495.13 | 9301.48 | 0.671805 |
| Temporal difference + critic confidence | 125.80 | 1494.99 | 9301.05 | 0.671677 |
| Amplitude direction alone | 125.87 | 1498.27 | 9283.48 | 0.673307 |
| Amplitude direction + score and unsigned gradient magnitude | 125.82 | 1497.70 | 9274.45 | 0.672705 |
| Previously released same-center direct, 900 updates | 126.20 | 1502.78 | 9043.52 | 0.664041 |
| Previously released spatial direct without observer, 1200 updates | 125.94 | 1493.66 | 9060.17 | 0.659278 |

| Gradient model versus comparator | Full-score MSE improvement [95% interval] |
|---|---:|
| Hard-negative vs ordinary direct | -0.254% [-0.755, +1.167] |
| Hard-negative vs calibrated direct direction | -0.058% [-0.112, +0.035] |
| Hard-negative vs temporal difference | -0.079% [-0.237, -0.002] |
| Hard-negative vs confidence-only amplitude | +0.055% [-0.242, +0.186] |
| Local paired vs ordinary direct | -0.223% [-0.715, +1.174] |
| Local paired vs calibrated direct direction | -0.026% [-0.071, +0.049] |
| Variance-scaled local vs affine center | +0.036% [+0.002, +0.109] |
| Local paired vs published direct, 900 updates | -1.217% [-2.910, +2.407] |

First-frame, early- and late-window physical MSE ×10⁶ use the same domain and file weights as the full-window calculation.

| Population and model | First frame | First five | Last five |
|---|---:|---:|---:|
| Original, center | 12.73 | 54.10 | 177.78 |
| Original, mixed | 12.73 | 54.11 | 177.70 |
| Original, local | 12.76 | 54.12 | 177.91 |
| Original, direct_plain | 12.75 | 54.23 | 178.10 |
| Original, temporal | 12.76 | 54.03 | 178.25 |
| Numerical, center | 128.72 | 547.32 | 2249.20 |
| Numerical, mixed | 128.11 | 548.11 | 2250.72 |
| Numerical, local | 127.98 | 546.80 | 2248.11 |
| Numerical, direct_plain | 130.73 | 548.22 | 2248.43 |
| Numerical, temporal | 130.36 | 546.98 | 2247.74 |
| Expanded, center | 1372.08 | 4018.67 | 12659.29 |
| Expanded, mixed | 1372.94 | 4020.82 | 12639.52 |
| Expanded, local | 1374.25 | 4014.27 | 12663.68 |
| Expanded, direct_plain | 1371.04 | 4010.76 | 12655.61 |
| Expanded, temporal | 1406.05 | 4020.27 | 12645.30 |

## Why classification and correction diverge

The critic receives the actual measured X, the seven previously issued forecasts and a candidate future. It outputs a scalar logit; higher means more plausible. The physical update uses a single derivative of that score with respect to the candidate future at the frozen center. Negative training examples include actual issued fields, a candidate carrying the true series’ per-pixel temporal Fourier amplitudes and the center’s phases, and a real future at the wrong time selected from the same domain by observed activity. True-path circular shifts preserve temporal power. Exact power was verified to a relative FFT error of 5.33 ×10⁻⁸ in the independent numerical audit. The power-only baseline is an eight-feature linear ranker fitted exclusively on temporal spectral band power on the same direction-training files.

| Ranker and source | True above center | True above exact-power path | True above other matched real path | True above cyclic shift |
|---|---:|---:|---:|---:|
| power-only / Original | 100.0% | 50.0% | 70.0% | 50.0% |
| raw / Original | 100.0% | 100.0% | 13.3% | 0.0% |
| mixed / Original | 100.0% | 100.0% | 100.0% | 100.0% |
| local / Original | 0.0% | 100.0% | 88.3% | 98.3% |
| power-only / Numerical | 89.5% | 50.0% | 65.4% | 50.0% |
| raw / Numerical | 99.5% | 66.6% | 24.5% | 24.1% |
| mixed / Numerical | 98.6% | 100.0% | 98.5% | 100.0% |
| local / Numerical | 68.2% | 100.0% | 83.1% | 94.6% |
| power-only / Expanded | 70.9% | 49.2% | 85.0% | 50.0% |
| raw / Expanded | 93.8% | 63.4% | 24.7% | 7.2% |
| mixed / Expanded | 97.2% | 100.0% | 98.4% | 95.3% |
| local / Expanded | 39.4% | 100.0% | 87.8% | 100.0% |

The power-only comparator can separate many real and issued paths and falls to chance under matched power. Hard-negative training recovers that ranking. Other physical differences and artifacts in phase-transplanted paths are possible, so this comparison only rules out the measured per-pixel temporal amplitude spectrum as a complete explanation. Wrong-time targets can be physically plausible in stationary conditions.

The columns below compare the raw score gradient to the *true remaining error after the frozen affine center*. The quiet spatial quartile uses one threshold per sample computed across the observed component and pixel activities. High temporal frequencies comprise real-FFT bins k ≥ 5 of the 20-frame signal, with correct two-sided power accounting.

| Source and direction | Raw physical cosine | Gradient energy in quiet quartile | Actual error energy there | High-frequency gradient fraction | High-frequency error fraction |
|---|---:|---:|---:|---:|---:|
| Original, mixed raw_physical | -0.006 | 65.2% | 0.8% | 18.4% | 3.6% |
| Original, mixed variance_scaled | -0.010 | 0.4% | 0.8% | 11.8% | 3.6% |
| Original, local raw_physical | 0.008 | 90.5% | 0.8% | 14.7% | 3.6% |
| Numerical, mixed raw_physical | 0.011 | 68.9% | 3.2% | 15.0% | 5.1% |
| Numerical, mixed variance_scaled | 0.029 | 1.3% | 3.2% | 12.2% | 5.1% |
| Numerical, local raw_physical | 0.039 | 81.3% | 3.2% | 24.8% | 5.1% |
| Expanded, mixed raw_physical | 0.004 | 53.4% | 12.3% | 28.1% | 3.6% |
| Expanded, mixed variance_scaled | 0.003 | 9.0% | 12.3% | 25.7% | 3.6% |
| Expanded, local raw_physical | 0.104 | 62.9% | 12.3% | 27.8% | 3.6% |

Multiplying by the observed local variance removes much of the concentration in quiet pixels, but the legal field result stays near the center. The matched direct direction and the temporal difference provide strong opportunity controls for target-informed coefficient fitting.

| Source and direction | Target-informed per-issue scalar gain | Target-informed signed tile gain | Target-informed positive-only tile gain |
|---|---:|---:|---:|
| Original, mixed | 0.22% | 10.12% | 4.20% |
| Original, local | 0.29% | 8.11% | 4.07% |
| Original, direct | 0.56% | 15.73% | 8.04% |
| Original, temporal | 0.49% | 14.34% | 6.49% |
| Numerical, mixed | 0.40% | 18.36% | 9.16% |
| Numerical, local | 0.36% | 16.66% | 8.57% |
| Numerical, direct | 0.48% | 23.30% | 12.24% |
| Numerical, temporal | 2.21% | 24.70% | 11.37% |
| Expanded, mixed | 0.38% | 15.72% | 6.93% |
| Expanded, local | 0.17% | 11.57% | 5.58% |
| Expanded, direct | 0.74% | 16.52% | 8.16% |
| Expanded, temporal | 0.46% | 12.97% | 5.56% |

The oracle table projects the held target onto the same legal candidate direction after tile RMS normalization. A single retrospective scalar and 320 independently fitted component/tile/lead coefficients are different ceilings. None is used for model or coefficient selection. All directions, including the ordinary temporal difference, benefit from target access. The large per-tile ceiling shows available field freedom, not a deployed solution.

## Final localized test

The global ranking loss need not order small displacements near the issued center. A final refit kept the architecture, four score evaluations per training sample and 600-update budget. It used symmetric perturbations of the center and actual target MSE to define the closer side of each tile. An auxiliary 15% preserved power-matched ranking. The scalar used at issue is still the mean of the original two-channel score map. The tests below use fresh source-validation directions. The probe containing Y−center is explicitly privileged and only used for diagnosis.

| Held source | Accuracy on true-residual probe | Accuracy on issued band disagreement | Accuracy on temporal difference | Accuracy on wrong-time probe |
|---|---:|---:|---:|---:|
| Original | 58.4% | 46.1% | 53.6% | 59.1% |
| Numerical | 79.4% | 60.3% | 62.4% | 59.7% |
| Expanded | 79.3% | 63.5% | 65.3% | 66.7% |

Increasing local ranking accuracy still left the physical point forecast behind the simple alternatives. The relevant bottleneck is the direction and magnitude of the forecast correction on independently held sources; separating realized trajectories from imperfect forecasts is considerably easier in this setting. These results cover one seed and a bounded critic family. They do not rule out another conditional energy, noise model or generative prior.

## Data, supervision and runtime

| Population | Direction fitting files / windows | Independent coefficient files / windows | Held files / windows |
|---|---:|---:|---:|
| Original | 25 / 725 | 6 / 174 | 15 / 60 |
| Numerical | 110 / 880 | 28 / 224 | 30 / 240 |
| Expanded | 14 / 148 | 4 / 48 | 18 / 72 |

The trained affine center is common to all predictions and comes from earlier source training and selection. The direction and coefficient heads use separate original files in this study. The source validation files have prior development use; this study made no new external-data reads. Every actual update uses measured future Y for supervision only. Neither historical predictions nor a teacher field serve as labels. Direction and coefficient heads consume the same input fields and fixed source splits. The ordinary direct head has the same 23,574 parameters, trunk and 600 optimization steps as each critic. Each of ten 409-parameter coefficient heads receives 300 updates; all initial errors and sample draws are matched within each stage. The shared coefficient architecture bounds this screen and can itself underfit. Gradient models require a single backward pass through the critic. Legal correction signs may differ by component, 8×8 tile and four-frame lead group.

| Model | Median correction-only ms | Median whole-issue ms |
|---|---:|---:|
| confidence | 4.03 | 100.00 |
| direct_plain | 1.20 | 96.43 |
| local | 4.04 | 101.25 |
| mixed | 4.01 | 100.13 |
| temporal | 2.25 | 99.83 |

Timings use five interleaved batch-one trials on the shared A100. Every audited full model took a single frozen native trajectory with four original labels, 99, 66, 33 and 0. The finite-difference error for the physical VJP was 0.000288 relative. Reusing an existing x,b,v triplet makes zero additional native calls. The standalone and cached interfaces are in `issue_plaus.py`. `reproduce.sh verify` checks the release and `reproduce.sh retrain` writes a separate temporary run. The package includes all 20 frame measurements, lag and fluctuation metrics, per-file confidence intervals, raw training losses, coefficient signs, negative controls and the 5:2 measured curves.
