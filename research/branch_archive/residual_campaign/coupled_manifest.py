"""Rebuild data, model, training and evaluation identities for the coupled arm."""
import hashlib
import json
from pathlib import Path
import pandas as pd
from common import ROOT as REF
from context_net import ROOT as CONTEXT
from queries import ROOT as OLD
from law import ROOT as LAW
from fit_state import WEIGHTS
from flow import PROTOCOL, CHECKPOINT, sha
from coupled_model import ROOT


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    basic=json.loads((REF/'inputs.json').read_text())
    obj={'frozen_cache':{k:{'sha256':v['cache'],'windows':len(v['rows']),
        'original_files':len({r['file'] for r in v['rows']})} for k,v in basic.items()},
         'formula':'e=y-v, sample returns physical e, observed entry returns v+e',
         'input_protocol':'frozen DiPred B(X), 20 observed frames, 20 future, four native evaluations, no extra sampling',
         'parent':'1db2baf9cbb73a8ef2a44f10b22ae677fec56bf3',
         'sha256':{}}
    native=json.loads(PROTOCOL.read_text())['frozen']
    actual=sha(CHECKPOINT)
    assert actual==native['packaged_checkpoint_sha256']
    obj['native_weights']=actual
    obj['native_protocol_sha256']=digest(PROTOCOL)
    for p in [OLD/'PROTOCOL.yaml',OLD/'freeze.json',OLD/'queries.py',OLD/'audit_scalar.pt',LAW/'law_all.pt',
              REF/'inputs.json',WEIGHTS/'direct_long_42_best.pt',WEIGHTS/'normalization.pt',
              *CONTEXT.glob('risk_Lwide_42*.pt')]:
        if p.exists():obj['sha256'][str(p.relative_to(OLD.parent))]=digest(p)
    for pat in ['coupled_*_best.pt','coupled_*_last.pt','coupled_*.py','COUPLED_PROTOCOL.md','coupled_env.sh']:
        for p in sorted(ROOT.glob(pat)):obj['sha256'][p.name]=digest(p)
    (ROOT/'COUPLED_IDENTITIES.json').write_text(json.dumps(obj,indent=2)+'\n')


if __name__=='__main__':main()
