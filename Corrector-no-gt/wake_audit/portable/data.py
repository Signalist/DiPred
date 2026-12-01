"""Source access for a clean extraction of the submission artifact."""
import json
import os
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "complement/results"
WEIGHTS = ROOT / "complement/weights"
SEEDS = (7, 42, 109)


def records(tag):
    return json.loads((ROOT/"source_cases.json").read_text())[tag]


def storage(row):
    return Path(os.environ.get("WAKE_ARRAYS", ROOT/"arrays")) / row["domain"] / row["kind"] / (Path(row["file"]).stem+".npy")


def cases(tag, turn="eval"):
    starts = range(0, 2641, 220) if turn=="train" else (0, 2770)
    return [dict(row, start=start) for row in records(tag) for start in starts]


def read(rows, start, count):
    frames = [np.load(storage(row), mmap_mode="r")[:,row["start"]+start:row["start"]+start+count] for row in rows]
    return torch.from_numpy(np.stack(frames)).to(os.environ.get("WAKE_DEVICE","cuda" if torch.cuda.is_available() else "cpu"))
