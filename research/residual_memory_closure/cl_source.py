"""Cached legal inputs from the frozen four-step DiPred training rollouts."""
import argparse
from functools import lru_cache
import os
import tempfile
from pathlib import Path

import numpy as np

import torch
import torch.nn.functional as F

from research.temporal_residual.data import HERE, ROOT, Native, correction, read, simple
from research.temporal_residual.evaluation import fingerprint, load_block, origins

SEEDS = (42, 7, 109)
STAGES = (99, 66, 33, 0)
CACHE = ROOT / ".cache/memory_closure/cl-study"


@lru_cache(maxsize=1)
def frozen_native():
    return Native()


@lru_cache(maxsize=3)
def frozen_simple(seed):
    return simple(seed)


def foundation_tape(native, history):
    clean = []
    handle = native.predictor.net.register_forward_hook(lambda _, args, value: clean.append(value))
    try:
        forecast = native(history.contiguous())
    finally:
        handle.remove()
    if len(clean) != len(STAGES):
        raise RuntimeError("Expected one four-step frozen DiPred call")
    # Preserve per-frame stage fields on an explicitly pooled feature grid.
    coarse = [F.avg_pool3d(x * native.std + native.mean, (1, 4, 4)) for x in clean]
    return forecast, torch.stack(coarse, dim=2)


def save_atomic(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+".",suffix=".partial",delete=False) as handle:
        temp=Path(handle.name)
        try:
            torch.save(payload,handle)
            handle.flush()
            temp.replace(path)
        finally:
            if temp.exists():
                temp.unlink()


@torch.no_grad()
def prepare(role, seed, batch_size):
    cache = CACHE / f"shared-{role}-B-{seed}.pt"
    if cache.exists():
        return
    legacy = CACHE / f"{role}-B-{seed}.pt"
    reused = torch.load(legacy,map_location="cpu") if legacy.exists() else None
    meta = origins(role)
    if reused is not None:
        assert reused["meta"] == meta
        initial_fields = reused["history"][:,0].clone()
        measured = reused["target"].clone()
        del reused
    native = Native()
    corrector = simple(seed)
    output = {key: [] for key in ("history", "backbone", "simple", "tape", "target")}
    for offset in range(0, len(meta), batch_size):
        ids = meta[offset:offset + batch_size]
        ix = slice(offset,offset+len(ids))
        history = initial_fields[ix].cuda() if legacy.exists() else load_block(ids,0)
        inputs = []
        counts = native.calls
        for _ in range(9):
            base, tape = foundation_tape(native, history)
            issued = base + correction(corrector, history, base)
            inputs.append((history, base, issued, tape))
            history = issued
        assert native.calls == counts + 9
        for i, key in enumerate(tuple(output)[:-1]):
            output[key].append(torch.stack([block[i] for block in inputs], 1).cpu())
        target = measured[ix] if legacy.exists() else torch.stack([load_block(ids,j+1) for j in range(9)],1).cpu()
        output["target"].append(target)
        print(role, seed, offset + len(ids), len(meta), native.calls, flush=True)
    save_atomic(dict(meta=meta, source=role, seed=seed, batches=native.calls, policy="shared SimpleRes",
                     **{key: torch.cat(parts) for key, parts in output.items()}), cache)


@lru_cache(maxsize=7)
def cylinder_extension(file):
    import pyarrow as pa
    row = next(r for r in read(HERE/"cylinder.json") if r["file"] == file)
    archive = Path(os.environ.get("PIV_ARCHIVE", ROOT.parents[1]/"OLD/DATASET-5PDE"))
    path = archive/row["geometry"]/"hf_dataset"/row["modality"]/row["shard"]
    with pa.memory_map(str(path)) as handle:
        reader = pa.ipc.open_stream(handle,options=pa.ipc.IpcReadOptions(included_fields=[0,1,2,13]))
        for _ in range(row["batch"]+1):
            batch = reader.read_next_batch()
        i = row["row"]
        assert batch["sim_id"][i].as_py() == file
        t = np.frombuffer(batch["t"][i].as_buffer(),"<f8")[::row["stride"]]
        s = row["start"]
        assert s+380 <= len(t) and np.allclose(np.diff(t),.02,atol=2e-5,rtol=0)
        fields = [np.frombuffer(batch[k][i].as_buffer(),"<f4").reshape(row["dims"])[::row["stride"]]
                  for k in ("u","v")]
        windows=[]
        for p in range(s,s+380,20):
            raw = torch.from_numpy(np.stack([a[p:p+20] for a in fields],axis=1))
            windows.append(F.interpolate(raw,size=(32,64),mode="area").transpose(0,1))
    seq = torch.cat(windows,dim=1).contiguous()
    assert fingerprint(seq[:,:200]) == row["window_sha"],file
    return seq


def rollout(net, native, corrector, initial, leads=None):
    """Issue on the model's own history, with no clock or horizon passed to the head."""
    if leads is not None and leads<1:
        raise ValueError("The requested forecast length must be positive")
    history, state = initial, None
    remaining=leads
    while remaining is None or remaining>0:
        if net.features.startswith("XPF"):
            b,tape=foundation_tape(native,history)
        else:
            b,tape=native(history.contiguous()),None
        s=b+correction(corrector,history,b)
        prediction, _, state=net(history,b,s,tape,state)
        yield prediction if remaining is None else prediction[:,:,:min(remaining,20)]
        history=prediction
        if remaining is not None:
            remaining-=20


def evaluation_block(meta,j):
    if j<=9 or not meta[0].get("external"):
        return load_block(meta,j)
    return torch.stack([cylinder_extension(m["file"])[:,20*j:20*(j+1)] for m in meta]).cuda()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--roles", nargs="+", default=["fit", "calibration"])
    cli.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    cli.add_argument("--batch-size", type=int, default=20)
    args = cli.parse_args()
    for seed in args.seeds:
        for role in args.roles:
            prepare(role, seed, args.batch_size)
