"""Repeat the full registered resolution comparisons at the remaining paired seeds."""

from pathlib import Path

from hidden_resolution import RESOLUTION, ResolutionReadout, detailed
from matched_training import run


HERE=Path(__file__).resolve().parent

if __name__=="__main__":
    for seed in (7,109):
        run(ResolutionReadout,RESOLUTION,detailed,HERE/"resolution_repeat"/str(seed),
            HERE/"RESOLUTION_PROTOCOL.md",__file__,seed)
