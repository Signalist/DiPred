"""Record lawful projected hidden features during the original Native trajectory."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from acquire import CACHE
from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from fit_horizon_state import save_receipt
from issue_prospective_band import TIMES
from local_context_operator import pool
from medium_matching import matched_ids
from ridge_data import FOLDS
from state_data import Native
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
RECORD = ROOT/"captured"
CHANNELS = 16
WINDOWS_PER_BATCH = 16


def tensor_keys(x):
    return [hashlib.sha256(q.numpy().tobytes()).hexdigest() for q in x.detach().cpu().float().contiguous()]


def projection(n, width, seed):
    data = torch.randn(n,width,dtype=torch.float64,generator=torch.Generator().manual_seed(seed))
    return torch.linalg.qr(data).Q.float()


class Capture:
    def __init__(self):
        self.native = Native()
        network = self.native.net.net
        self.network = network
        self.pre = projection(network.out.in_channels,CHANNELS,10932).cuda()
        self.mid = projection(network.mid.b.out_channels,CHANNELS,33016).cuda()

    @torch.inference_mode()
    def __call__(self, observed):
        if observed.ndim!=5 or observed.shape[1:]!=(2,20,32,64) or not observed.isfinite().all():
            raise ValueError("Expected only the 20 observed physical frames")
        steps, pre, mid, clean = [], [], [], []

        def register(_, args):
            steps.append(int(args[1][0]))

        def final_map(_, args, estimate):
            output = estimate.unflatten(1,(2,20))*self.native.std+self.native.mean
            clean.append(pool(output))
            reduced = F.avg_pool2d(args[0],4).float()
            pre.append(torch.einsum("ncxy,cp->npxy",reduced,self.pre))

        def mid_map(_, __, activation):
            mid.append(torch.einsum("ncxy,cp->npxy",activation.float(),self.mid))

        handles = (self.network.register_forward_pre_hook(register),
                   self.network.out.register_forward_hook(final_map),
                   self.network.mid.register_forward_hook(mid_map))
        try:
            issued = self.native(observed.contiguous())
        finally:
            for handle in handles:
                handle.remove()
        assert steps==TIMES and len(pre)==len(mid)==len(clean)==4
        torch.testing.assert_close(clean[-1],pool(issued),rtol=1e-5,atol=3e-6)
        hidden = torch.cat((torch.stack(pre,dim=2),torch.stack(mid,dim=2)),dim=1)
        fields = torch.stack(clean,dim=1)
        assert hidden.shape==(len(observed),2*CHANNELS,4,8,16)
        assert fields.shape==(len(observed),4,2,20,8,16) and hidden.isfinite().all() and fields.isfinite().all()
        return issued,fields,hidden


def unique_observations(data, folds):
    fields, roster = {}, []
    for f, _ in enumerate(FOLDS):
        if f not in folds:
            continue
        a,b,held,matches,*_ = data.fold(f)
        cut = len(a.data["rows"])
        indices = matched_ids(matches,cut)
        slots = [(a,"fit",indices["measured"]),(b,"fit",[i-cut for i in indices["numerical"]])]
        slots += [(p,"held",list(range(len(p.data["rows"])))) for p in held]
        for panel, use, ids in slots:
            observed = panel.data["x"][ids].cpu()
            previous = panel.data["refs"]["native"][ids].cpu()
            regime = "measured" if panel.scope.startswith("measured") else "numerical"
            metadata = panel.data["rows"].iloc[ids][["file","group","rate","boundary"]].to_dict("records")
            for identity,key,x,b in zip(metadata,tensor_keys(observed),observed,previous):
                if key in fields:
                    old_x, old_b = fields[key]
                    assert torch.equal(old_x,x)
                    assert (old_b-b).square().mean().sqrt().item()<2e-4
                else:
                    fields[key]=(x.clone(),b.clone())
                roster.append(dict(fold=f,role=use,scope=panel.scope,medium=regime,observed_sha256=key,**identity))
        print("bound observation identities",f,len(fields),flush=True)
    return fields,pd.DataFrame(roster)


def cache(folds, smoke=False):
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    dataset = MatchedWindows()
    cases, roster = unique_observations(dataset,folds)
    capture = Capture()
    raw = inspect.getmodule(Native)
    identity = dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PROTOCOL.md"),source=dataset.provenance,
                    native_weight_sha256=sha_file(raw.CHECKPOINT),
                    model=sha_file(inspect.getfile(type(capture.network))),native_sample=sha_file(inspect.getfile(Native)),
                    stages=TIMES,initialization="native sign=0",channels_each=CHANNELS,
                    projection_seeds=[10932,33016],folds=list(folds),
                    observed_digest_sequence=hashlib.sha256("".join(cases).encode()).hexdigest())
    if not smoke and (RECORD/"receipt.json").exists():
        note=json.loads((RECORD/"receipt.json").read_text())
        if note["identity"]!=identity:
            raise ValueError("Cached feature identity differs from this request")
        file=CACHE/note["cache"]
        assert sha_file(file)==note["cache_sha256"]
        print("verified issued hidden features",note["unique_windows"],file,flush=True)
        return
    selected = list(cases)[:8] if smoke else list(cases)
    clean,hidden,checks=[],[],[]
    for start in range(0,len(selected),WINDOWS_PER_BATCH):
        batch=selected[start:start+WINDOWS_PER_BATCH]
        observed,expected=(torch.stack(q).cuda() for q in zip(*(cases[k] for k in batch)))
        point,stage,state=capture(observed)
        rmse=(point-expected).square().mean((1,2,3,4)).sqrt().cpu()
        assert rmse.max()<2e-4,rmse.max()
        clean_stored, hidden_stored = stage.cpu().half(),state.cpu().half()
        rounded=(stage.cpu()-clean_stored.float()).flatten(1).square().mean(1).sqrt()
        assert torch.isfinite(hidden_stored).all() and rounded.max()<.002
        checks.extend(dict(observed_sha256=k,native_cache_rms_m_s=d,clean_fp16_rms_m_s=q)
                      for k,d,q in zip(batch,rmse.tolist(),rounded.tolist()))
        clean.append(clean_stored)
        hidden.append(hidden_stored)
        if start % (8*WINDOWS_PER_BATCH)==0 or start+len(batch)==len(selected):
            print("captured native windows",start+len(batch),len(selected),"max forecast RMS",float(rmse.max()),flush=True)
    if smoke:
        return
    RECORD.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True,parents=True)
    token=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:20]
    file=CACHE/f"single_native_hidden_{token}.pt"
    staged=file.with_suffix(".partial")
    torch.save(dict(identities=selected,clean=torch.cat(clean),hidden=torch.cat(hidden)),staged)
    staged.replace(file)
    roster.to_csv(RECORD/"roster.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    pd.DataFrame(checks).to_csv(RECORD/"prediction_parity.csv",index=False)
    save_receipt(RECORD,"receipt.json",identity=identity,cache=file.name,cache_sha256=sha_file(file),
                 unique_windows=len(selected),roster_rows=len(roster),new_native_denoises=len(selected)*4,
                 train_labels_stored=False,new_confirmation_opened=0)


class HiddenArchive:
    def __init__(self):
        self.receipt=json.loads((RECORD/"receipt.json").read_text())
        archive=CACHE/self.receipt["cache"]
        assert sha_file(archive)==self.receipt["cache_sha256"] and not self.receipt["train_labels_stored"]
        raw=torch.load(archive,map_location="cpu",weights_only=True)
        self.index={k:i for i,k in enumerate(raw["identities"])}
        assert len(self.index)==self.receipt["unique_windows"]
        self.clean,self.hidden=raw["clean"],raw["hidden"]

    def lookup(self, observed):
        ids=[self.index[k] for k in tensor_keys(observed)]
        return self.clean[ids].to(observed),self.hidden[ids].to(observed)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    cache((0,) if args.smoke else tuple(range(len(FOLDS))),args.smoke)
