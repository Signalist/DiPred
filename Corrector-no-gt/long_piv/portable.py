"""Verify the original seal across both supported repository layouts without changing any digest."""
import argparse
import copy
import json
from pathlib import Path
from . import freeze
from .targets import COHORTS,cache_confirm
from .acquire import checksum

# The public pre-score commit a754fbe contains the untouched manifest.
SEAL_SHA256='fa2c93aa8a9d032d92513df62f83c937422cbff51e93e9144135d13d5de54d43'


def verified():
    assert checksum(freeze.SEAL,'sha256')==SEAL_SHA256
    original=json.loads(freeze.SEAL.read_text())
    portable=copy.deepcopy(original)
    raw=portable['assets']['original']
    current=freeze.assets()['original']
    old_names=[k for k in raw if Path(k).name=='current.pt']
    new_names=[k for k in current if Path(k).name=='current.pt']
    assert len(old_names)==len(new_names)==1
    old,new=old_names[0],new_names[0]
    if old!=new:
        assert new not in raw
        raw[new]=raw.pop(old)
    freeze.verify(portable)
    return portable


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['check','cache'])
    ap.add_argument('--domains',nargs='+',default=COHORTS)
    args=ap.parse_args()
    view=verified()
    if args.mode=='cache':
        for domain in args.domains:
            cache_confirm(domain,view)
