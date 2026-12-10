"""Collect terminal pre-readout components on the original Native trajectory."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from acquire import CACHE
from acquire_poitiers import sha_file
from data_band import MatchedWindows
from fit_horizon_state import save_receipt
from hidden_cache import RECORD as EARLIER, tensor_keys, unique_observations
from issue_prospective_band import TIMES
from ridge_data import FOLDS
from run_innovations import read_json
from state_data import Native
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
RECORD = ROOT/"features"
BATCH = 16


def projections(layer):
    """Row and null directions of one virtual 3×3 terminal convolution patch."""
    w = layer.weight.detach().cpu().double()
    no,ni,k,l = w.shape
    assert (no,ni,k,l)==(40,48,3,3) and layer.groups==1
    assert layer.padding==(1,1) and layer.stride==(1,1) and layer.dilation==(1,1)
    matrix = w.flatten(1)
    _,s,v = torch.linalg.svd(matrix,full_matrices=False)
    assert s[-1]>1e-6
    row = v.mT
    center = torch.eye(ni*k*l,dtype=torch.double)[:,4::9]
    candidates = center-row@(row.mT@center)
    null,r = torch.linalg.qr(candidates)
    assert torch.linalg.svdvals(r)[-1]>.01
    torch.testing.assert_close(null.mT@null,torch.eye(ni,dtype=w.dtype),rtol=0,atol=1e-11)
    error = (matrix@null).abs().max().item()
    assert error<1e-11,error
    combined = torch.cat((row,null,center),dim=1)
    kernels = combined.mT.to(device=layer.weight.device)
    row_reconstruct = (matrix@row).to(device=layer.weight.device)
    return kernels,row_reconstruct,dict(projection_error=error,rank=int(len(s)),row=40,null=48,center=48,
                                        sigma_min=float(s[-1]),sigma_max=float(s[0]))


class TerminalCapture:
    def __init__(self):
        self.native = Native()
        self.network = self.native.net.net
        self.kernels,self.reconstruct,self.info = projections(self.network.out)

    @torch.inference_mode()
    def collect(self, observed, issue):
        steps,parts,checks = [],[],[]

        def record_step(_,args):
            steps.append(int(args[1][0]))

        def record_patch(layer,args,result):
            if steps[-1]!=TIMES[-1]:
                return
            n,_,h,w = args[0].shape
            unfolded = F.unfold(args[0],kernel_size=3,padding=1).view(n,432,h,w)
            patch = F.avg_pool2d(unfolded,4).movedim(1,-1).to(torch.float64)
            projected = F.linear(patch,self.kernels)
            known, null, center = projected.split((40,48,48),dim=-1)
            actual = F.avg_pool2d(result,4).movedim(1,-1)
            flat_w = layer.weight.flatten(1).to(torch.float64)
            bias = layer.bias.to(torch.float64)
            physical = F.linear(patch,flat_w,bias)
            reconstruct = F.linear(known,self.reconstruct,bias)
            rms = (reconstruct-physical).flatten(1).square().mean(1).sqrt()
            sampling_arithmetic = (actual-physical).flatten(1).square().mean(1).sqrt()
            assert rms.max()<1e-10,rms
            assert sampling_arithmetic.max()<.002,sampling_arithmetic
            parts.append(tuple(t.movedim(-1,1).to(args[0]) for t in (known,null,center)))
            checks.append(torch.stack((rms,sampling_arithmetic),dim=1).cpu())

        handles = [self.network.register_forward_pre_hook(record_step),
                   self.network.out.register_forward_hook(record_patch)]
        try:
            issued = issue(observed)
        finally:
            for h in handles:
                h.remove()
        assert steps==TIMES and len(parts)==1
        return issued,parts[0],checks[0]

    def __call__(self, observed):
        return self.collect(observed,self.native)


def run(smoke):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    data = MatchedWindows()
    cases, roster = unique_observations(data,(0,) if smoke else tuple(range(len(FOLDS))))
    earlier = read_json(EARLIER/"receipt.json")
    if not smoke:
        assert len(cases)==earlier["unique_windows"]
        assert hashlib.sha256("".join(cases).encode()).hexdigest()==earlier["identity"]["observed_digest_sequence"]
    system = TerminalCapture()
    p = inspect.getmodule(Native).CHECKPOINT
    identity = dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PROTOCOL.md"),upstream=sha_file(EARLIER/"receipt.json"),
                    weight=sha_file(p),stages=TIMES,counts=system.info,windows=len(cases),one_trajectory=True,
                    no_labels_in_features=True)
    RECORD.mkdir(exist_ok=True,parents=True)
    note = RECORD/"receipt.json"
    if not smoke and note.exists():
        old = read_json(note)
        assert old["identity"]==identity and sha_file(CACHE/old["cache"])==old["cache_sha256"]
        return
    selected = list(cases)[:BATCH] if smoke else list(cases)
    rows,keep = [],[]
    for i in range(0,len(selected),BATCH):
        ids = selected[i:i+BATCH]
        x,y = (torch.stack(b).cuda() for b in zip(*(cases[k] for k in ids)))
        issued,values,check = system(x)
        drift = (issued-y).flatten(1).square().mean(1).sqrt().cpu()
        assert drift.max()<2e-4,drift.max()
        keep.append(tuple(t.cpu().half() for t in values))
        rows.extend(dict(observed_sha256=k,native_rms_m_s=float(e),row_reconstruction_rms=float(d[0]),native_arithmetic_rms=float(d[1]))
                    for k,e,d in zip(ids,drift,check))
        if i%(BATCH*8)==0 or i+len(ids)==len(selected):
            print("terminal patch components",i+len(ids),len(selected),float(drift.max()),float(check[:,0].max()),flush=True)
    if smoke:
        pd.DataFrame(rows).to_csv(RECORD/"smoke_parity.csv",index=False)
        return
    digest = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:20]
    stored = CACHE/f"native-terminal-null-patches-{digest}.pt"
    pending = stored.with_suffix(".partial")
    torch.save(dict(keys=selected,fields={k:torch.cat(g) for k,g in zip(("row","null","center"),zip(*keep))}),pending)
    pending.replace(stored)
    pd.DataFrame(rows).to_csv(RECORD/"parity.csv",index=False)
    roster.to_csv(RECORD/"roster.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    save_receipt(RECORD,"receipt.json",identity=identity,cache=stored.name,cache_sha256=sha_file(stored),
                 windows=len(cases),replayed_native_denoises=4*len(cases),new_confirmation_opened=0)


class PatchArchive:
    def __init__(self):
        self.proof=read_json(RECORD/"receipt.json")
        f=CACHE/self.proof["cache"]
        assert sha_file(f)==self.proof["cache_sha256"]
        values=torch.load(f,map_location="cpu",weights_only=True)
        self.by_key={k:i for i,k in enumerate(values["keys"])}
        assert len(self.by_key)==self.proof["windows"]
        self.features=values["fields"]

    def lookup(self,x):
        order=[self.by_key[k] for k in tensor_keys(x)]
        return {k:v[order].to(x) for k,v in self.features.items()}


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--smoke",action="store_true")
    choose=args.parse_args()
    configure()
    run(choose.smoke)
