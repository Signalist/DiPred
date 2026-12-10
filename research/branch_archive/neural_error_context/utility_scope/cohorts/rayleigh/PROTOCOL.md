# Rayleigh–Bénard convection transfer

The ten selected simulations span five Rayleigh levels from 10⁶ to 10¹⁰, with one Prandtl number below one and one above one at each level. `reservation.json` identifies original files, archive member slots, size, coordinate digests and all native times. Repeated member-slot numbers across parameter files can share a random seed. One simulation contributes two 20→20 windows, starting at native indices 0 and 160. Each original receives equal weight. The Well provides the test files under CC BY 4.0. [Publisher archive](https://huggingface.co/datasets/polymathic-ai/rayleigh_benard)

The velocity array uses the publisher's x and y axes. The two ordered velocity components are transposed to DiPred image layout, then averaged in equal 4×8 blocks to 32×64. The transform preserves each velocity component's spatial mean. Retain the publisher's nondimensional units and source model normalization. Adjacent saved simulation times differ by 0.19725–0.31785 across the selected records. Temporal comparisons use successive saved frames. The roof and floor, heat-driven forcing, coordinate aspect ratio and variable saved cadence differ from the source wake data.

The candidate lock `../../fixed_center/prospective_lock.json` was committed as `6aa630df` before issuance. Its digest begins `b4485e1f2e`; `binding.json` pins the candidate lock, loader, registration and metadata code. Each of 20 forecasts uses one trajectory and four native denoises. `cache.json` lists input, truth, frozen backbone, normalization, direct-corrector, full selected-member identity and cache hashes. The iterator passes future truth separately to the scorer. Per-frame digests for 200 raw and pooled fields can be regenerated from the selected member. The 25 unassigned files and four other members in each selected file retain their unopened velocity fields.

Run in this directory with the repository's `setup.sh` environment. `register_metadata.py` reads HDF5 attributes and coordinate arrays only. The binding already exists and is checked prior to reading fields. Scoring commands for the model suite live in `../../fixed_center`.

```bash
source ../../../setup.sh
export PYTHONPATH="$PWD/..:$PYTHONPATH"
python register_metadata.py
python rb_panel.py bind ../../fixed_center/prospective_lock.json
OMP_NUM_THREADS=1 python rb_panel.py issue
OMP_NUM_THREADS=1 python content.py
python reduce_scopes.py
```

`content.py` independently hashes all 2,000 selected two-component fields at full spatial and deployment resolution. The original order and fixed five-distinct-frame inclusion rule determine the sensitivity cohort. Every one of the 45 within-group pairs shared only its initial field. The smallest full-trajectory RMS difference divided by the two trajectories' pooled RMS speed was 1.0171. Cross-checks against 110,418 previously seen distinct projected fields, including the twelve issued shear records and all scored Seoul windows, found zero matches. The comparison covers the exact order of components, cadence and projection used in prior scoring. Historical data absent from local retained records and any nonpublic upstream pretraining remain unknown. Source-specific tokens in five older research directories produced zero matching readable research documents subject to the limits recorded in `prior_search.json`.

Both reporting cohorts therefore contain the same ten trajectories. `point_both_scopes.csv` retains all 92 pre-issued point arms, and `probability_both_scopes.csv` retains all 15 arms with six queries. All scored windows, forecasts and hypotheses stay registered. Historical and physical content never enter arm selection or rank filtering. Seed 42's signed correction improved full-window MSE by 0.827% against matched affine across these files; seeds 7 and 109 yielded +0.158% and −0.164% MSE reductions. On seed 42 the power-only control gained 0.910%. History-only H gained 15.073%. These particular totals supply little evidence that the signed increment improves on the power or history controls. Each original remains a single unit of replication.
