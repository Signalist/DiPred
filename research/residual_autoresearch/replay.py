"""Refit a complete registered pilot in an isolated directory and compare all tensors."""
import contextlib
import tempfile
from pathlib import Path
from unittest.mock import patch
import torch
from research.temporal_residual.data import simple
from . import state_train
from .record import OUT,MODELS,experiment,write,sha


def main():
    arm="S-LT-271-400"
    spec=simple(42)
    fit=state_train.dataset("fit",spec);val=state_train.dataset("validation",spec)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        @contextlib.contextmanager
        def audit_event(eid,parent,hypothesis,cfg):
            with experiment("REFIT-"+eid,eid,"Independent seeded retraining, identical physical cases",cfg) as stat:
                yield stat
                stat["result"]="refit.json"
        with patch.object(state_train,"OUT",root),patch.object(state_train,"MODELS",root),patch.object(state_train,"experiment",audit_event):
            state_train.train("S-LT",271,400,fit,val)
            actual=torch.load(root/(arm+".pt"),map_location="cpu")["model"]
            original=torch.load(MODELS/(arm+".pt"),map_location="cpu")["model"]
            assert actual.keys()==original.keys()
            diffs={k:float((actual[k]-v).abs().max()) for k,v in original.items()}
            for k,v in original.items():torch.testing.assert_close(actual[k],v,atol=1e-6,rtol=1e-5)
            write(OUT/"refit.json",dict(original_sha=sha(MODELS/(arm+".pt")),max_abs_by_tensor=diffs,
                exact=all(v==0 for v in diffs.values()),seed=271,simple_seed=42,steps=400))


if __name__=="__main__":main()
