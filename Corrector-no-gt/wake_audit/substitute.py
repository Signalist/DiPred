"""Supplement matched-clock interventions with the fixed common-reference substitution arms."""
import argparse
import tempfile
from pathlib import Path
from types import FunctionType
from . import intervene
from .engines import ROOT

def run(tag):
    # Identical sample construction, release times and score windows as the frozen intervention program.
    with tempfile.TemporaryDirectory(dir=str(ROOT.parent/'.cache'/'wake-audit')) as tmp:
        folder=Path(tmp);(folder/'results').mkdir()
        scope=dict(intervene.run.__globals__,ROOT=folder,ARMS=('local_handoff','matched_open'))
        FunctionType(intervene.run.__code__,scope)(tag)
        (folder/'results'/f'interventions_{tag}.csv.gz').replace(ROOT/'results'/f'substitution_{tag}.csv.gz')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');run(p.parse_args().tag)
