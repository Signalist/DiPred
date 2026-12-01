# Reproduce the measured-wake evaluation

For a clean environment, use the anonymous supplement and its top-level README. It contains the public source-data manifest, provider acquisition script, exact weights, ablation and scoring programs, and machine-readable results. See [portable instructions](portable/README.md). On the original scientific worktree, source the study environment and run the modules from the parent of wake_audit.

```sh
source env.sh
python -m wake_audit.lock verify
python -m wake_audit.evaluate forced_test
python -m wake_audit.evaluate historical --folder .cache/complement/independent-viv
python -m wake_audit.acquire .cache/wake-audit/sealed
python -m wake_audit.evaluate sealed --folder .cache/wake-audit/sealed
python -m wake_audit.tank_clock evaluate .cache/wake-audit/sealed
python -m wake_audit.analysis --sealed
python -m wake_audit.figures
python -m wake_audit.paper_numbers
python -m wake_audit.package wake_audit/submission/supplement.zip
```

To build the paper put the official 2027 author kit on the LaTeX search path, enter paper/, and run pdflatex on main.tex twice. The rendered paper uses the anonymous conference style. The official author-kit ZIP used for this build has SHA-256 52384a2a4f32e562755e44ced55a58f857f8706425f2f04904190f613531801e. The clock interventions and manufactured study use the commands in the portable README. The historical cost benchmark reads eight already available input arrays and measures warm and cold inference for 200 and 1,200 frames. Thresholds and condition labels are never selected on the prospective outcomes. The source SHA-256s and acquisition catalogs bind the inputs to a specific version. The public registration is recoverable from corr commits 26d4f71, 14c37f5 and ff10a0b. All 26 scientific assets were retrieved from ff10a0b and independently hashed against the manifest.

The review package was tested outside the study source tree with only runtime dependencies on PYTHONPATH. Replaying source historical assessment (13,500 rows), the five historical tank measurements (875 rows) and manufactured transport (972 rows) reproduced the archived tables within relative tolerance 1e-6 and absolute tolerance 2e-10. A single source array rebuilt independently from the publisher Arrow shard matched the archived file SHA-256 byte-for-byte. A clean load also evaluated the historical state-dependent policy. Replay checks shared scientific assumptions with the study. They do not supply independent human review.

The complete paper and associated derived material should credit Hu et al., RealPDEBench (ICLR 2026), and Franck Kerherve, Recherche Data Gouv V1 (2026). Preserve provider conditions when redistributing derived data. The upstream Fourier operator retains its Apache license, commit attribution and notice. [RealPDEBench paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/aed13d8a5ee83a9c6880285b69d0ba81-Abstract-Conference.html) · [French VIV record](https://doi.org/10.57745/HPA87O)

## Final anonymous replay

The final review ZIP has SHA-256 `2c9a5d804fea189fc6cefe1c2ae03fbfc5c117936dd9795e6870eab7525a2cdf`. A separate extraction verified its file manifest and frozen scientific assets, then replayed all twelve unseen records from the provider archives. All 2,100 primary rows and 864 crossed-clock rows matched the public results within the same tolerances. Reaggregation matched 3,744 paired comparisons, 2,249 condition-level scores, 195 clock contrasts and 120 matched accuracy/cost rows. All 493 records in the consolidated history have a payload SHA-256. None of these checks constitutes human scientific sign-off.
