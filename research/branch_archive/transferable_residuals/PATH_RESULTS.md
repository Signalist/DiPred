# Frozen point forecasts corrected with a learned local transition

The primary model first issues a BIV-trained direct point forecast. A convolutional network trained on measured 4→1 velocity changes predicts the next increment along that already-issued path. At each lead its defect is the difference between this learned increment and the issued increment. Two coefficients fitted on the original training trajectories weight the instantaneous defect and its cumulative sum. The direct forecast stays frozen. All twenty defects are evaluated in parallel, using the past four true frames only to initialize the beginning of the issued sequence. There is no future observation, distillation or additional DiPred evaluation. Each reported deployment uses one seed.

## Prospective physical outcomes

Scores average the risks of three separately issued seed models. Each gain below uses the total 20-frame physical MSE of the stated comparator as denominator. The first panel was locked for the precision head. For the anchored defect, results on its 27 files are exploratory. The second panel was locked at `7bd3a72` for the anchored defect and its two-coefficient linear/kinematic competitors. The official foil panel was locked at `03ac4f0` for a stricter comparison with same-capacity learnable dynamics and direct residual targets.

| Panel / geometry | Files | Gain vs BIV | vs 7×7 linear defect | vs same-size direct residual network | vs refitted SimpleRes |
|---|---:|---:|---:|---:|---:|
| Second / controlled cylinder | 10 | 2.48% | 2.22% | 0.95% | 6.33% |
| Second / cylinder | 11 | 0.90% | 0.68% | 1.77% | 6.04% |
| Second / FSI | 4 | 1.15% | 0.53% | 3.43% | 4.25% |
| Third / foil | 19 | 11.06% | 9.99% | 7.23% | 22.94% |

The matched path-network comparisons on the second panel were designed after its initial use. The third panel confirmed that predicting a true transition on a measured history beats a direct residual output from the same history architecture on every selected foil file. A more demanding matched control trains the same network to predict the next true field starting from the issued history. Relative to this control, the anchored full-foil gain was 0.93% [0.59%, 1.27%], with 16/19 wins. On second-panel controlled cylinders this control instead wins by about 0.75%. Raw per-seed, file, origin and lead scores are in `*_path_leads.csv.gz`, paired intervals in `*_path_pairs.csv`.

Retaining the learned physical direction does more than a fitted amplitude change of the original BIV and strong correction directions. A two-coefficient, fit-only amplitude-projected retraining loses most of the gain. On ordinary cylinders the time-independent component of the predicted defect accounts for virtually all of it. Their within-window dynamic MSE relative to BIV *increases* by 0.09% on the second panel. On the same panel it decreases by 0.63% in controlled cylinders and 1.82% in FSI. On foil it decreases by 5.55%. The point benefit is narrower than a general claim of recovered frame dynamics. See `path_ablation_summary.csv` and `*_path_pairs.csv`.

## Absolute performance changes the interpretation

The third foil panel has a large absolute mismatch in the reference trajectory. The anchored model has MSE about 495.15 × 10⁻⁶ versus BIV at 556.75 × 10⁻⁶. A physical prediction that repeats the twenty-frame observed mean has **20.57 × 10⁻⁶**. Last-frame persistence is also much stronger than the neural point candidates on FSI. These are legitimate deployment comparisons. Dividing by BIV alone would overstate practical capability. The campaign therefore continues with an explicit test of reference reliability and learned history forecasting. For the two cylinder panels the physical history controls are substantially more competitive tests than zero; their exact scores are recorded alongside all models in the next audit.

The 19 foil records use one file from each eligible Reynolds group and two nonoverlapping origins. Acquisition-level equivalence and pretraining membership are not independently established. No files were dropped by result. The FSI cadence is in acquisition frames. The principal conclusion concerns an operational point corrector for a fixed diffusion trajectory. Marginal and six-query probabilities are evaluated separately. The 90% foil query intervals remain severely undercovered even when CRPS improves. See `foil_mechanism_query_summary.csv`.

Empirical tendency correction is established. Techniques that learn corrective tendencies from historical nudging and apply them inside a simulator already address model discrepancy. Here a measured local transition checks an already-issued single diffusion path with the original process held fixed. Low-rank Gaussian dependence and batch inverse-variance weighting are also existing ideas. Novel claims about those general constructions are unwarranted. [Watt-Meyer et al.](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2021GL092555) · [Salinas et al.](https://proceedings.neurips.cc/paper/2019/hash/0b105cf1504c4e241fcc6d519ea962fb-Abstract.html) · [Mai et al.](https://arxiv.org/abs/2107.04497)

Use `source setup.sh && python issue_anchored.py observed.npy prediction.npy` from this directory. Use `python mechanism_panel.py reserve`, `python score_path_controls.py foil` and `python centre_distribution.py confirm reserve foil` on the versioned cached inputs to reproduce the comparisons. The BIV and anchored paths took median 18.97 and 19.30 ms respectively in the same timing session. Timings taken under other shared GPU loads should be read independently.
