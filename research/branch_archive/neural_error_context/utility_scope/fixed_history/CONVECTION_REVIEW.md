# Independent Rayleigh–Bénard convection review

The new fixed-center model did not meet its advancement criterion. At seed 42, the eight-direction signed branch reduced physical MSE over its own frozen strong affine center by 0.83%. Seeds 7 and 109 changed MSE by +0.16% and −0.16%. Neither a stable incremental gain nor an advantage over the separately refitted X-only model emerged.

The score file contains all 92 forecasts for 20 leads, at two prespecified starts on each of 10 files spanning five Rayleigh numbers. One simulation member was registered per physical parameter file, with two files at each Rayleigh number. The model binding matched the preregistered prospective lock. All ten cached history and truth array hashes were distinct, and the smallest relative RMS difference between the complete paired windows of two files was 0.635. A separate issue of nine original or trained forecasts from physical inputs reproduced 3,600 lead losses. The maximum absolute discrepancy was 2.53×10⁻⁹. The history-only physical and restricted-bank entry points also agreed within the independently tested tolerance. No new checkpoint selection used these files.

## Full-window comparisons

Positive percentages favor the signed field. Each source of comparison used the same registered inputs and file-level reductions. Three head seeds share each respective frozen center.

| Reference | Seed 42 | Seed 7 | Seed 109 |
|---|---:|---:|---:|
| Same frozen full affine center | +0.83% | +0.16% | −0.16% |
| Corresponding retrained fixed X-only field | −7.73% | −9.85% | −8.53% |
| Power-context retrain, retaining signed directions | −0.08% | +0.23% | +0.01% |
| Raw-action retrain | +1.73% | +0.38% | +1.74% |
| Historical empirical mixture | −10.92% | −11.67% | −12.03% |
| Historical six-expert FFORMA | −34.89% | −35.80% | −36.24% |

Full also had +24.82% at seed 42 relative to native DiPred. Its MSE of 7,501.8×10⁻⁶ compares with 6,963.5 for the X-only field, 6,763.4 for empirical, 5,561.3 for six-expert FFORMA, and 5,638.4 for a single stable AR fit to observed, temporally centered velocity levels. That individual observation-only model nearly matched the strongest evaluated combination. These frozen references were scored directly on the same full velocity fields.

## File and regime checks

| Rayleigh number | Frozen full center | Fixed full, seed 42 | Fixed history, seed 42 | Fixed power, seed 42 | Empirical | FFORMA6 |
|---:|---:|---:|---:|---:|---:|---:|
| 10⁶ | 2,856.5 | 2,964.4 | 2,424.0 | 2,923.2 | 2,089.7 | 1,383.7 |
| 10⁷ | 4,199.4 | 4,219.6 | 3,189.9 | 4,210.2 | 3,940.9 | 2,619.8 |
| 10⁸ | 11,838.2 | 11,611.9 | 10,667.0 | 11,607.6 | 10,609.3 | 8,323.2 |
| 10⁹ | 10,758.0 | 10,565.3 | 10,394.9 | 10,598.9 | 9,562.2 | 8,692.8 |
| 10¹⁰ | 8,169.9 | 8,147.9 | 8,141.5 | 8,138.1 | 7,614.9 | 6,786.9 |

All values are mean physical velocity MSE ×10⁶. Seed 42 improved over its frozen center on eight files and three of five Rayleigh groups. It improved over the history refit on two files, over empirical on four files, and over FFORMA6 on three files; group averages favored each of these three competitors at every Rayleigh number. The file/parameter family is the unit of replication. Across five Rayleigh clusters, the descriptive 95% bootstrap interval for the primary +0.83% was −1.05% to +1.66%. Seed 42 lost 1.29% against its center at the first start and gained 0.86% at the later start. The later window dominated total error, as its center MSE was 14,890.8×10⁻⁶ against 237.9×10⁻⁶ at the early start. Window counts in this design are balanced; absolute physical magnitudes drive this difference.

## Dynamic quality and interpretation

Seed 42 reduced temporal-mean MSE from 3,346.4 to 3,252.0 ×10⁻⁶ while raising de-meaned dynamic MSE from 4,218.0 to 4,249.8. MSE increases were 0.25% for lag-one increments and 0.24% for lag-four increments. Both other signed seeds also increased all three temporal errors. The raw-action comparison supports a limited benefit from the measured directions within the tested representation, but signed contextual evidence added no consistent gain over the matched power retrain. Lower point error in the primary seed came from its mean correction.

The source comparison favored the full branch in four of five domains and the source-pooled score. On this new simulation family the source ordering against pure history reversed. Different Rayleigh and Prandtl values in one system do not replace a second simulator or additional initial conditions at each parameter pair. The X-only replacement changes both available inputs and direction diversity, so its win establishes a strong counterexample to needing the native-dependent field bank on these cases. The evidence supports recording a negative transfer result and closing the universal point/dynamics claim for this candidate.
