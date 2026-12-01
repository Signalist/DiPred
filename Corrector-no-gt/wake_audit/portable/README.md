# Matched observation clocks and the value of early neural calls

Run the commands from the extracted directory, using a fresh Python environment with the packages in requirements.txt. SHA256SUMS checks every file supplied in the archive. The review manifest checks 26 inputs, including model selection, data identities and all model weights. Public Git commit identifiers are removed from the review copy of the manifest, registration heading and optional lock-creation command. The directional predictions, forecasting and scoring programs, and all weight bytes are preserved. The non-anonymous public archive retains the original registrations and checksums. The frozen forecasts and tank evaluations support CPU or CUDA. The original training, source clock interventions and latency benchmark use CUDA. Timing in the manuscript is from an NVIDIA A100 80 GB and is device-dependent.

```sh
sha256sum -c SHA256SUMS
python -m wake_audit.lock verify
python get_tank.py historical tank-old
python get_tank.py sealed tank-new
python -m wake_audit.evaluate historical --folder tank-old --device cuda
python -m wake_audit.evaluate sealed --folder tank-new --device cuda
python -m wake_audit.tank_clock evaluate tank-new --device cuda
python -m wake_audit.analysis --sealed
python -m wake_audit.figures
```

There are seventeen approximately 1 GB water-channel archives. Acquisition verifies the publisher MD5 and resumes range downloads. The published POD donor library for the auxiliary clock experiment was constructed from the five historical cases. To rebuild it use a disposable copy and run `python -m wake_audit.tank_clock prepare tank-old`. A refit can have different floating-point bytes. Preserve the archived weights to replay the preregistered test.

```sh
python prepare_source.py forced_fit forced_dev forced_test --shards shards
python -m wake_audit.evaluate forced_dev
python -m wake_audit.evaluate forced_test
python -m wake_audit.clock_factor forced_test
python -m wake_audit.reclock forced_test
python -m wake_audit.intervene forced_test
python -m wake_audit.manufactured
python -m wake_audit.curves accuracy
python -m wake_audit.curves timing
```

An existing local mirror can be passed as `--shards /path/to/RealPDEBench`. To check one record first, use `python prepare_source.py forced_fit --file 1781_0.5.h5`. Arrays are stored under arrays/ by default. WAKE_ARRAYS can point to an existing, checksum-matched cache with subdirectories controlled_cylinder/real. For CPU source evaluation set WAKE_DEVICE=cpu and pass --device cpu. Source records are identified by public shard SHA, Arrow batch and row, raw velocity digest and projected array SHA. Three seeds, beginnings for supervised training and all development configurations are documented in the source and result tables. The full neural and analog archive is provided so primary replay requires no training. On a disposable copy, `python -m wake_audit.small` repeats the small-network training, `python -m wake_audit.fit` repeats the cheap-expert search, and `python -c 'from complement.references import forced_backbones,fit_library; forced_backbones();fit_library("forced")'` rebuilds the wide model and source analog. Do not overwrite the frozen weights used to verify the prospective predictions.

The distributed tables are measurements and derived summaries. Raw fields are obtained from the original repositories. RealPDEBench's pinned data card specifies CC BY-NC 4.0. The France VIV data release uses Etalab Open Licence 2.0. Attribution, conditions and changes apply to derived data. Source processing pools both velocity components onto 32×64. For France VIV it also decodes physical units, selects a common physical crop and masks missing measurements. The bundled Fourier operator includes its original Apache-2.0 license and upstream notice. [RealPDEBench pinned release](https://huggingface.co/datasets/AI4Science-WestlakeU/RealPDEBench/tree/0ae4426085d250787f96d5456bc0d30ce5f277d2) · [VIV dataset and authors](https://doi.org/10.57745/HPA87O)

A row in eval_*.csv.gz is one origin/seed/method/window. Primary cost is scored for the complete autonomous forecast. Aggregate origins and seeds within file, then files within a physical condition. Training, repeated origins and the multiple velocities at the same tank do not create independent facilities. Negative values of relative skill mean greater error than the named baseline.
