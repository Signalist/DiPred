"""Train the fixed-parameter coarse/detail matched comparisons."""

from pathlib import Path

from hidden_resolution import RESOLUTION, ResolutionReadout, detailed
from matched_training import run


HERE=Path(__file__).resolve().parent
if __name__=="__main__":
    run(ResolutionReadout,RESOLUTION,detailed,HERE/"resolution_fit",HERE/"RESOLUTION_PROTOCOL.md",__file__,42)
