"""Fit matching local, prefix and look-ahead context readers."""

from pathlib import Path

from boundary_data import design
from hidden_context import BoundaryReadout,ROUTES
from matched_training import run


HERE=Path(__file__).resolve().parent

if __name__=="__main__":
    run(BoundaryReadout,ROUTES,design,HERE/"context_fit",HERE/"CONTEXT_PROTOCOL.md",__file__,42)
