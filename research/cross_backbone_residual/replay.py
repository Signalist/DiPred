"""Check historical source code and the bytes of the matched archived inputs."""
import sys
import torch
from .data import RUNS,OUT,RAW,MAN,ARMS,source,predictor,configure,field,write_json,digest
import h5py

@torch.no_grad()
def main():
    sys.path.append(str(RUNS.parent))
    from joint20_physical_meanrisk import Joint20PhysicalMeanRisk
    configure()
    old_input=RUNS/"clean_direct20_reliability_20261108/fields/history_development_0.pt"
    h=torch.load(old_input).cuda()
    for i,r in enumerate(MAN["files"]["development"]):
        with h5py.File(RAW/r["file"]) as f:assert torch.equal(h[i].cpu(),field(f,0))
    records=[]
    for kind in ARMS[1:]:
        m=predictor(kind);original=Joint20PhysicalMeanRisk().cuda().eval()
        ck=torch.load(source(kind)/kind/"model.pt")
        (original.net if "cnn" in kind else original).load_state_dict(ck["model"])
        x=(h-m.mu)/m.sd
        if "cnn" in kind:z=original.net(torch.zeros_like(x),x.new_full((len(x),),99,dtype=torch.long),x)
        else:z=original.sample_grad(x,500000,sign=0)
        out=(z+x[:,:,-1:] if kind.startswith("delta") else z)*m.sd+m.mu
        a=torch.load(source(kind)/"issued/development_0.pt")[kind]
        saved=(a["mean"] if isinstance(a,dict) else a).to(out)
        diff=(out-saved).abs()
        assert torch.equal(m(h),out) and diff.max()<1e-4
        records.append(dict(model=kind,original_graph_max=0.,original_vs_saved_max=float(diff.max()),
                original_vs_saved_rms=float(diff.square().mean().sqrt()),history_sha=digest(old_input)))
    write_json(OUT/"graph-replay.json",records)
if __name__=="__main__":main()
