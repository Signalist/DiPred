"""Historical predictors, chronological raw issue tapes and trajectory-local memory."""
import json
import os
from pathlib import Path
import hashlib
import h5py
import numpy as np
import torch
from torch import nn
from model import Physical20Net, PhysicalDiffusion20
from research.revealed_residual_ts.data import ROOT, RAW, Native, configure, field, fingerprint, digest, write_json

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CACHE = ROOT / ".cache/cross-backbone-residual"
RUNS = Path(os.environ.get("DIPRED_FORECAST_RUNS", ROOT.parent/"Forecast/Runtime/runs"))
MAN = json.loads((ROOT/"metadata/manifest.json").read_text())
ARMS = ("dipred", "delta_fourstep", "delta_cnn", "state_fourstep", "state_cnn")
PRIMARY = ARMS[:3]
BB = OUT/"backbones"
for directory in (OUT, CACHE, BB):
    directory.mkdir(parents=True, exist_ok=True)

def loadjson(p):
    return json.loads(p.read_text())

def source(k):
    return RUNS/("clean_deterministic_fourstep_20261109" if "fourstep" in k else "clean_physical_direct20_20261109")

class Historical(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        norm = torch.load(BB/"normalization.pt", map_location="cpu")
        self.register_buffer("mu", norm["mean"])
        self.register_buffer("sd", norm["std"])
        self.model = Physical20Net() if "cnn" in kind else PhysicalDiffusion20()
        self.model.load_state_dict(torch.load(BB/(kind+".pt"), map_location="cpu")["model"])

    def forward(self, h):
        x = (h-self.mu)/self.sd
        if "cnn" in self.kind:
            z = self.model(torch.zeros_like(x), x.new_full((len(x),),99,dtype=torch.long), x)
        else:
            z = self.model.sample(x, seed=None)
        if self.kind.startswith("delta"):
            z = z+x[:,:,-1:]
        return z*self.sd+self.mu

def predictor(k):
    return (Native() if k=="dipred" else Historical(k).cuda()).eval().requires_grad_(False)

def rows(role):
    return sorted(MAN["files"][{"fit":"train","val":"calibration","dev":"development","test":"test"}[role]],key=lambda r:r["file"])

def layout(role,row):
    origin = 200 if role=="fit" else 40
    return origin,min(30,(row["frames"]-origin)//20-1)

def warm_sources():
    folder=ROOT/"research/simpleres_regression/results"
    lock=loadjson(folder/"extended-lock.json")
    files={int(seed):folder/f"extended-{lock['design']}-{seed}.pt" for seed in lock["weights"]}
    for seed,path in files.items():assert digest(path)==lock["weights"][str(seed)]
    return dict(origin=str(folder.relative_to(ROOT)),selection_rule=lock["rule"],sha256=lock["weights"],
                kind=torch.load(files[42],map_location="cpu")["kind"])

def recover():
    import shutil
    training = {r["file"] for r in rows("fit")}
    assert len(training)==47 and len(set.union(*(set(r["file"] for r in rows(s)) for s in ("fit","val","dev","test"))))==81
    ref=loadjson(ROOT/"results/deterministic_fourstep/protocol.json")["source_sha256"]
    manifest=RUNS/"clean_direct20_20261107/manifest.json"
    assert digest(manifest)==ref["runs/clean_direct20_20261107/manifest.json"]==digest(ROOT/"metadata/manifest.json")
    norm=manifest.parent/"normalization.pt"
    assert digest(norm)==ref["runs/clean_direct20_20261107/normalization.pt"]
    shutil.copyfile(norm, BB/norm.name)
    hashes={}
    for k in ARMS[1:]:
        folder=source(k); frozen=loadjson(folder/"frozen.json")
        assert set(frozen["fit_files"])==training and frozen["fit_frame_range"]==[0,200]
        p=folder/k/"model.pt"; ck=torch.load(p,map_location="cpu")
        assert ck["manifest_sha256"]==digest(manifest) and ck["steps"]==6000 and ck["fit_split"]=="train"
        assert digest(p)==frozen["artifacts"][k+"/model.pt"]
        hashes[k]=digest(p);shutil.copyfile(p,BB/(k+".pt"))
    nat=Native()
    old=RUNS/"physical20_augmented_dynamics_20261109/augmented_diffusion/model.pt"
    proof=loadjson(ROOT/"metadata/reliability/provenance.json")
    assert digest(old)==proof["source_artifacts"][str(old.relative_to(RUNS.parent))]
    ck=torch.load(old,map_location="cpu")
    for key,value in nat.predictor.state_dict().items():
        assert torch.equal(value.cpu(),ck["model"][key]),key
    hashes["dipred"]=nat.provenance()["checkpoint_sha256"]
    write_json(OUT/"sources.json",dict(hashes=hashes,manifest=digest(manifest),normalization=digest(norm),
        warm_sources=warm_sources(),native=nat.provenance(),native_training=loadjson(old.parent.parent/"protocol.json"),
        roles={s:[r["file"] for r in rows(s)] for s in ("fit","val","dev","test")},
        historical_training={k:loadjson(source(k)/"protocol.json") for k in ARMS[1:]}))

@torch.no_grad()
def replay():
    # Compare to old actual forecasts with their original full-file batch geometry.
    checks={}
    for split in ("development",):
        group=MAN["files"][split]
        h=[]
        for row in group:
            with h5py.File(RAW/row["file"]) as f:h.append(field(f,0))
        h=torch.stack(h).cuda()
        for k in ARMS[1:]:
            ref=torch.load(source(k)/"issued"/(split+"_0.pt"),map_location="cpu")[k]
            ref=ref["mean"] if isinstance(ref,dict) else ref
            d=(predictor(k)(h).cpu()-ref).abs()
            assert d.max()<1e-4,(k,d.max())
            checks[k]=dict(max=float(d.max()),rms=float(d.square().mean().sqrt()),files=len(h))
    write_json(OUT/"historical-replay.json",checks)

def tape_file(role,file):
    return CACHE/(role+"-"+file+".pt")

@torch.no_grad()
def prepare(role):
    models={k:predictor(k) for k in ARMS}
    for row in rows(role):
        file=row["file"];path=tape_file(role,file)
        if path.exists():continue
        start,n=layout(role,row)
        with h5py.File(RAW/file) as src:
            h=field(src,start);ws=[h];bs={k:[] for k in models};ids=[]
            for j in range(n):
                for k,net in models.items():
                    bs[k].append(net(h[None].cuda())[0].cpu())
                ids.append([fingerprint(h)]+[fingerprint(bs[k][-1]) for k in models])
                h=field(src,start+(j+1)*20);ws.append(h)
        state=dict(w=torch.stack(ws),b={k:torch.stack(v) for k,v in bs.items()},ids=ids)
        tmp=path.with_suffix(".tmp");torch.save(state,tmp);tmp.replace(path)
        print(role,file,n,flush=True)

class Bank:
    """GPU tape. Only index j-1 or earlier is exposed as residual history."""
    def __init__(self,role,kind):
        h=[];b=[];y=[];ix=[];self.meta=[]
        for row in rows(role):
            start,n=layout(role,row)
            z=torch.load(tape_file(role,row["file"]),map_location="cpu")
            off=len(ix)
            for j in range(n):
                ix.append([off+j-i if j>=i else -1 for i in range(1,9)])
                self.meta.append((row["file"],j,start+j*20,row["re"]))
            h.append(z["w"][:-1]);y.append(z["w"][1:]);b.append(z["b"][kind])
        self.h,self.b,self.y=[torch.cat(v).cuda() for v in (h,b,y)]
        self.r=torch.cat([self.y-self.b,torch.zeros_like(self.b[:1])])
        self.ix=torch.tensor(ix,device="cuda")
        self.warm=np.flatnonzero(np.array([r[1] for r in self.meta])>0)
        self.scale=float((self.y-self.b).square().mean().sqrt())
    def inputs(self,i,k):
        prior=self.ix[i,:k]
        return self.h[i],self.b[i],self.r[prior],(prior>=0)

if __name__=="__main__":
    import sys
    configure()
    for job in sys.argv[1:]:
        if job=="recover":recover();replay()
        else:prepare(job)
