"""Score the same physical observed targets without opening future labels."""
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from dense_support import OUT as DENSITY, observed_dense
from episode_data import Support
from fit_clock_support import ROOT
from issue_centres import CHOICES, observed
from physical_inputs import CUTS
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from train_prefix import configure

OUT=ROOT/"auxiliary"


@torch.no_grad()
def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    expert=Support()
    measurements=[]
    input_hashes={}
    for domain in CHOICES:
        p,path=observed(domain)
        input_hashes[domain]=sha_file(path)
        for start in range(0,len(p["rows"]),8):
            q=p["rows"][start:start+8]
            rates=torch.tensor([r["rate"] for r in q],device="cuda")
            x=p["x"][start:start+8].cuda().contiguous()
            v=torch.where(rates[:,None,None,None,None]==1,x[:,:,1::2],x[:,:,-10:]).contiguous()
            _,_,dense=observed_dense(x,rates,expert)
            for t,cut in enumerate(CUTS):
                h=v[:,:,:cut].contiguous()
                verify=v[:,:,cut:cut+4]
                estimate=expert.ff(h)[:,:,:4]
                mse=(verify-estimate).square().mean((1,2,3,4))
                persistence=(verify-h[:,:,-1:]).square().mean((1,2,3,4))
                for row,r in zip(q,torch.stack((mse,dense[:,t],persistence),dim=1).cpu().tolist()):
                    measurements.append(dict(domain=domain,cut=cut,**{k:row[k] for k in ("file","group","origin","boundary","rate")},
                                             sparse=r[0],dense=r[1],persistence=r[2]))
    frame=pd.DataFrame(measurements)
    assert len(frame)==128*len(CUTS)
    slow=frame[frame.rate.eq(2)]
    assert (slow["dense"]-slow["sparse"]).abs().max()<1e-8
    reference=pd.read_csv(DENSITY/"auxiliary_observed_mse.csv")
    for cut in CUTS:
        selector=["domain","file","origin","rate"]
        atom=frame[frame.cut.eq(cut)].merge(reference,on=selector,validate="one_to_one")
        assert len(atom)==128
        assert (atom["dense"]-atom[f"cutoff{cut}_mse"]).abs().max()<1e-8
    frame.to_csv(OUT/"windows.csv",index=False)
    summary=[]
    for (domain,rate,cut),b in frame.groupby(["domain","rate","cut"]):
        w=b.groupby(["group","file"])[["dense","sparse","persistence"]].mean()
        for a,ref in (("dense","sparse"),("sparse","persistence"),("dense","persistence")):
            summary.append(dict(domain=domain,rate=rate,cut=cut,arm=a,reference=ref,**boot(w[[a,ref]],gain)))
    result=pd.DataFrame(summary)
    result.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(Path(__file__)),observation_archives=input_hashes,observed_labels_only=True,
          real_future_reads=0,added_denoises=0,rows=len(frame),products={k.name:sha_file(k) for k in OUT.glob("*.csv")}))
    print(result.query('rate==1').to_string(index=False),flush=True)


if __name__=="__main__":
    main()
