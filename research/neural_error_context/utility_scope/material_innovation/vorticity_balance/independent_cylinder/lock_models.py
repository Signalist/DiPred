"""Pin the existing predictor and all four upstream mechanism controls."""

from pathlib import Path
import subprocess

from acquire_poitiers import HERE, METADATA, metadata, sha_file, write
from issue_prospective_band import CHECKPOINT
from motion_controls import RESULTS as PARALLEL, SEEDS
from register_prospective_band import verify_models
from run_innovations import read_json

LOCK = HERE / "models.json"
VORT = HERE.parent
TIMING = VORT / "native_query_timing"
STATE = VORT / "residual_state" / "results"


def verify():
    metadata()
    full = verify_models()
    paths = {
        "prospective_code": VORT / "prospective_full_band" / "issue_prospective_band.py",
        "original_native_geometry": VORT / "prospective_full_band" / "verification.json",
        "normalization_and_sampling_checkpoint": CHECKPOINT,
        "upstream_parallel": PARALLEL / "receipt.json",
        "direction_source_proof": TIMING / "reflection" / "receipt.json",
        "recurrence_source_proof": TIMING / "recurrence" / "receipt.json",
        "state_data": VORT / "residual_state" / "data_receipt.json",
    }
    marker = read_json(paths["upstream_parallel"])["parameters"]["motion_parallel"]
    controls = {}
    for seed in SEEDS:
        name = str(seed)
        rec = STATE / name
        rec_hash = read_json(rec / "receipt.json")["heads"]["motion_support"]["weights"]["600"]
        rec_reflected = TIMING / "reflection" / name
        par_reflected = TIMING / "recurrence" / name
        models = {
            "rec_aligned": (rec / "motion_support_600.pt", rec_hash),
            "rec_reflected": (rec_reflected / "motion_support_600.pt",
                              read_json(rec_reflected / "training.json")["head"]["weights"]["600"]),
            "par_aligned": (PARALLEL / "motion_parallel" / name / "parallel_600.pt", marker[name]["weights"]["600"]),
            "par_reflected": (par_reflected / "parallel_600.pt",
                              read_json(par_reflected / "training.json")["model"]["weights"]["600"]),
        }
        controls[name] = {}
        for key, (path, binding) in models.items():
            assert sha_file(path) == binding, (seed, key)
            controls[name][key] = binding
    return dict(protocol=sha_file(HERE / "PROTOCOL.md"), implementation=sha_file(Path(__file__)),
                publisher=sha_file(METADATA), full_model_identity=full, control_weights=controls,
                pipeline_files={k: sha_file(p) for k, p in paths.items()},
                native_steps=[99, 66, 33, 0], observation_frames=20, target_frames=20)


def lock_models():
    binding = verify()
    if LOCK.exists():
        proof = read_json(LOCK)
        assert proof["bindings"] == binding
        return proof
    current = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    proof = dict(code_source_commit=current, bindings=binding, external_velocity_values_read=0, forecast_count=0)
    write(LOCK, proof)
    return proof


if __name__ == "__main__":
    lock_models()
