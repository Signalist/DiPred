"""Fit and score the registered coordinate-reflection intervention."""
import argparse
import importlib.util
import json
from pathlib import Path

import torch

from direction_data import HERE,file_hash
from reflection_alignment import ReflectionInnovation
from score_alignment import run as score
import score_alignment

ARMS=("free","history_free")

def fit_module():
    script=HERE/"fit_signed.py"
    spec=importlib.util.spec_from_file_location("signed_transfer_fit_reflection",script)
    fit=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fit)
    return fit

def run(out,seed,steps):
    fitter=fit_module()
    fitter.Innovation=ReflectionInnovation
    fitter.run(out,ARMS,seed,steps)
    for a in ARMS:
        p=out/f"{a}_{seed}_{steps}.pt"
        st=torch.load(p,map_location="cpu")
        st["issue_operator"]="reflection"
        torch.save(st,p)
        receipt=out/f"{a}_{seed}_{steps}_identity.json"
        r=json.loads(receipt.read_text())
        r.update(checkpoint_sha=file_hash(p),reflection_code=file_hash(HERE/"reflection_alignment.py"),
                 wrapper_code=file_hash(Path(__file__)))
        receipt.write_text(json.dumps(r,indent=2)+"\n")
    score_alignment.Innovation=ReflectionInnovation
    score(out,[seed],steps,ARMS)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps",type=int,default=1800)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--out",type=Path,default=HERE/"reflection")
    a=p.parse_args()
    run(a.out,a.seed,a.steps)
