# Prospective measured and simulated time-resolved flows

The two registrations use the unmodified source DiPred, source normalization and one four-denoise forecast per 20→20 window. Truth stays separate from the inputs passed to the correctors. This directory records registration, data handling and source identities. The model owner's separate prospective lock supplies all candidates, controls and evaluation endpoints.

| | NTNU experiment 3 | MeshGraphNets CylinderFlow |
| --- | --- | --- |
| System | Measured water-channel PIV during wave onset, Trondheim | COMSOL incompressible flow past a cylinder in a channel |
| Selection | Runs 1 and 31 in each of four physical conditions (3A/3B turbulence × e011/e018 waves); eight original ZIP archives | Eight original simulation records selected by predetermined hash in one official 100-record test object; 92 records reserved |
| Time | All eight released time vectors directly verified. Each has 750 consecutive values 0.06666667 s apart. Windows start at 0 and 710. | Publisher metadata states 600 saved frames at dt 0.01. Windows start at 0 and 560. |
| Physical region | Measured X/Y arrays cover 0…0.50905 m horizontally and −0.49758…0.01147 m vertically. The registered submerged rectangle is x=0.04…0.47 m, z=−0.30…−0.08 m with original U/V in m/s. | Directly verified each static triangle, node-coordinate and boundary map. The common all-fluid rectangle spans x=0.56681955…1.60000002, y=0…0.41000000 in native coordinates. Each mesh covers all 32,768 quadrature points. |
| Replication and provenance | Four wave/inflow conditions, each with two separate recorded runs and two nested windows; one facility. The published directory maps individual runs and identifies their U, V, X, Y and T arrays. Sources are CC0 1.0. [DataverseNO](https://doi.org/10.18710/ZZPUNJ) · [experiment details](https://arxiv.org/html/2505.06891v1) | Eight different meshes and recordings in a single container from one benchmark. After binding, SHA and the published TFRecord checksum verify each complete selected record. Original repository provides the research download and example evaluation; the data-specific redistribution license is unverified. [Official distribution](https://github.com/google-deepmind/deepmind-research/tree/master/meshgraphnets) · [source metadata](https://storage.googleapis.com/dm-meshgraphnets/cylinder_flow/meta.json) |

`sampling_protocol.json` fixes the ROI, axes and coverage. For PIV, integrate the measured portion of each grid cell and require at least 50% measured physical area throughout all 40 frames. Any window that fails drops for every arm and appears in `coverage` with its exact minimum fraction. For the simulation, project linearly inside the issued mesh triangles using four by four physical quadrature in each target cell. Obstacle interiors lie upstream of the fixed ROI. Weights reproduce constants and horizontal and vertical linear coordinate fields on all eight meshes. Neither transform fits a gain or uses the measured velocity fields during registration. Native utility cannot be inferred from the site name or simulation; strong/weak strata require the separately frozen analysis.

`publisher_inventory.json`, `publisher_experiment3.txt`, `reservation.json`, `mesh_reservation.json` and `mesh_geometry.json` record the source identities and eligible samples. `history.json` found zero matching readable documents across five scientific workspaces, including TransPDE, using the recorded exact and broad terms. Read permissions, missing binary or private ledgers, alternative dataset names and unknown third-party pretraining limit any claim of historical independence. The raw measurement archive requires approximately 1.996 GB of selected compressed U/V members across the eight recordings; waveform/derived fields and other runs in each ZIP can remain remote. The full selected simulation payloads require about 108 MB; 92 unassigned simulations stay unopened.

The freeze guard and static data scripts were run before dynamic access. `metadata_check.log` verifies both guards and both geometries. An initial ZIP64 locator check rejected a publisher archive advertising zero total disks despite having the entire central directory on disk zero. The successful reader cross-checks both disk IDs, entry counts, record length and directory endpoint. The original exception is retained in `initial_zip64_quirk.log`.

## Reproduce and issue

From this directory in the source environment, registration reads only metadata and coordinates. The public README is included under the dataset's CC0 license. Only the small headers and static fields requested by these scripts are transferred.

```bash
source ../../../setup.sh
export PYTHONPATH="$PWD:$PWD/..:$PWD/../..:$PYTHONPATH"
python download_metadata.py
python archive_registration.py
python mesh_register.py
OMP_NUM_THREADS=1 python mesh_geometry.py
python history.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python metadata_check.py
```

The model owner's verified freeze unlocks the scoring interface. `bind(role, path)` expects a JSON `files` mapping with repository-relative or absolute model dependency paths and SHA-256 values. It pins the complete candidate lock, source-backbone/adaptor and data processing files. `iteration(role)` emits one `(obs, y, rows)` per original eligible acquisition. `obs` includes `x,b,v,f,linear,simple`. Row keys retain file, member, physical origins, native time and group. The iterator creates a paired rejection receipt even when no window in a requested acquisition meets the coverage rule.

```python
from cohorts.ntnu.new_panel import bind, iteration

bind("ntnu", model_lock)
bind("meshgraphnets", model_lock)
for role in ("ntnu", "meshgraphnets"):
    for obs, y, rows in iteration(role):
        score_frozen_models(obs, y, rows)
```
