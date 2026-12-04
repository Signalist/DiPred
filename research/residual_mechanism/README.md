# DiPred residual mechanism experiments

[中文研究报告](REPORT.md) · [20-frame lead curves](results/lead-curves.png) · [200-frame lead curves](results/long200/long-curves.png)

Run at the root of the TS checkout. This study uses the published native checkpoint, the three restored SimpleRes fits, the original velocity HDF5 files, and an NVIDIA CUDA device. The reference environment used Python 3.8, PyTorch 1.14.0a0+44dac51, CUDA 12.0 and an A100 80 GB. Set `DIPRED_DATA_ROOT` to the directory containing the original files if the shared project layout differs. The existing project dependencies include NumPy, pandas, h5py and Matplotlib. Native and older SimpleRes reproduction instructions are in [the baseline study](../simpleres_regression/README.md).

## Issue a forecast

```python
from research.residual_mechanism.deploy import Predictor

# history is physical velocity [batch, 2, 20, 32, 64] in (u,v) order.
short = Predictor(horizon=20)(history)
blocks = Predictor(horizon=200, stride=20)(history)
single = Predictor(horizon=200, stride=1)(history)
```

Each forecaster can be constructed once and reused. Outputs have shape `[batch, 2, horizon, 32, 64]`. An explicit `method="simple"` or `method="native"` selects the corresponding baseline. For long predictions the default family at each stride is determined by the five source-validation files, averaging the three seed scores. The eligible families are listed in long200/select.py. Historical models, shared-history interventions and ablation-only retrainings are evaluated separately. The default released model uses seed 42. [Selection ranking](results/long200/deployment.json) · [Checked input histories and cached scores](results/entrypoint-check.json)

## Reproduce

The following are bash commands. Run sequentially on one GPU to avoid contention between training jobs. The second path in PYTHONPATH is the optional site-specific dependency directory. Raw data and large caches stay outside Git.

```bash
export PYTHONPATH="$PWD:$PWD/../Forecast/Runtime/.deps"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1

python -m research.residual_mechanism.common
python -m research.residual_mechanism.diagnostics
python -m research.residual_mechanism.identifiability
python -m research.residual_mechanism.null_test
python -m research.residual_mechanism.transport_probe
python -m research.residual_mechanism.evolution
python -m research.residual_mechanism.train
python -m research.residual_mechanism.evaluate
python -m research.residual_mechanism.summarize

python -m research.residual_mechanism.long200.data
python -m research.residual_mechanism.long200.drift
python -m research.residual_mechanism.long200.train
python -m research.residual_mechanism.long200.parallel
python -m research.residual_mechanism.long200.single
python -m research.residual_mechanism.long200.trajectory
python -m research.residual_mechanism.long200.trajectory --detach
python -m research.residual_mechanism.long200.trajectory --no-initial
for stage in base heads single trajectory detach input; do
    python -m research.residual_mechanism.long200.evaluate "$stage"
done
python -m research.residual_mechanism.long200.historical
python -m research.residual_mechanism.long200.select
python -m research.residual_mechanism.long200.summarize
python -m research.residual_mechanism.costs
python -m research.residual_mechanism.audit
```

For the larger 200-frame head, the executed validation schedule was 0, 450 and 900 updates. The pilot compared the 450-step autonomous validation path to its step-zero autonomous SimpleRes path and selected the 900-step budget. The original JSON also contains a 150-step field from the short-horizon screen. The saved training traces and executable long schedule specify the actual checkpoints. Both shared and corrected feedback paths were scored.

For inference or re-scoring with the released weights, skip training. Long training and scoring resume completed arms from their traces or NPZ files. For a fresh refit use a separate checkout and an empty study output directory, keeping the baseline results intact, then run the commands in order. The short fitter also resumes from the checkout-local `.cache/residual-mechanism` directory. The raw files and frozen trajectory caches can be shared read-only.

## Inputs, scoring and output schema

- The source manifest maps complete trajectories to 41 fit files, 5 selection files, 12 development files and 22 historical confirmation files. The 22 are the union of the original calibration and test records. The 462 short full-track windows cover the same 22 files. [Registered short origins](results/splits.json) · [Long origins and source hashes](results/long200/sources-fit.json)
- All models receive only the original 20 observed physical frames and quantities computed from them. B is one deterministic native call using four denoiser evaluations over one physical 20-frame block. The channel normalizer and the predictor come from the frozen checkpoint. SimpleRes follows its own fitted input normalization and outputs a physical velocity change scaled by 0.02. The new readouts are label-supervised. [Baseline replay](results/baseline-replay.csv) · [Short protocol](protocol.json) · [Closed-loop gradient control](long200/trajectory-protocol.json) · [Stride-one training protocol](long200/single-protocol.json)
- Short `results/lead-{role}-{seed}.npz` contains window-aligned `trajectory`, `start`, and arrays `{method}.mse`, `{method}.A`, `{method}.Q` indexed by window, velocity channel and physical lead. `SimpleRes.mse` is the paired reference. The compressed per-window CSV also contains mean, fluctuation, consecutive increment and quadrant statistics. [File-level physical measures](results/trajectory-errors.csv.gz)
- Long `results/long200/leads/{role}-{stride}-{method}-{seed}.npz` contains physical MSE, A, Q, reference MSE, within-block power, consecutive increment error and four equal spatial quadrants. Arrays are indexed by window, channel, then lead (200), block mean (10) or consecutive transition (199). A and Q use the **independent, same-stride SimpleRes feedback path** as reference. Local A and Q instead compare the issued field to F evaluated on the model's own current inputs. For native, SimpleRes and PDF these local metrics are placeholders with zero increment. For the one-call parallel decoder they reuse the independent reference. Only learned feedback-head local metrics have the one-step intervention interpretation. Explicit shared-path heads use their shared local F. [Trajectory-weighted comparisons](results/long200/comparisons.csv) · [Per-seed values](results/long200/seed-scores.csv)
- Summary MSE weights physical u and v, space and leads equally, then averages origins within file and files equally. Seeds are paired by the restored SimpleRes seed. The 95% intervals resample files jointly across methods and average seeds within each file. Fivefold source probes split whole files. Small five-file selection intervals have limited precision. Windows and seeds do not increase the number of independent trajectories. Positive percentage gain means lower MSE. [Costs](results/costs.csv)
