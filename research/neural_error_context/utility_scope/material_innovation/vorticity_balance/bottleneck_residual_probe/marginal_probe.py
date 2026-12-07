"""Separate the conditional latent increment and attribute its physical error."""
from types import SimpleNamespace

import pandas as pd
import torch

from acquire import fingerprint
from acquire_poitiers import sha_file,write
from capture_bottleneck import load
from latent_probe import OUT as FIT,REGULARIZATION,ROOT,extract,infer
from observed_attention import rows as physical_rows
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from score_external import GZIP
from spectral_phase_data import load as panels
from train_prefix import configure

OUT=ROOT/"marginal"
ARMS=("deep","deep_change","skip","deep_shift","physical_nonlinear")


@torch.no_grad()
def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    fitted=read_json(FIT/"receipt.json")
    archive,_=panels()
    data=[]
    diagnostics=[]
    for domain,p in archive.items():
        stages=load(domain)
        assert stages["observations"]==[fingerprint(x) for x in p.x.cpu()]
        r=torch.tensor([x["rate"] for x in p.rows],device=p.x.device)
        inputs=extract(p.x,p.history,p.proxy,p.base,p.pure,p.native,{k:stages[k].cuda() for k in ("clean","deep","skip")},r)
        for fold,group in enumerate(FOLDS):
            _,held=fold_arrays(p.rows,group)
            hist,physical,levels=inputs
            x=(hist[held],physical[held],{k:v[held] for k,v in levels.items()})
            center=p.base[held].cpu()
            target=p.target[held].cpu()
            e=target-center
            labels=[p.rows[j] for j in held]
            meta=SimpleNamespace(target=target,rows=labels,mask=torch.ones_like(target[:,0],dtype=torch.bool))
            for reg in REGULARIZATION:
                f=FIT/f"readouts_{domain}_{fold}_{reg:g}.pt"
                assert fitted["products"][f.name]==sha_file(f)
                values=torch.load(f,map_location="cuda",weights_only=False)
                physical_delta=infer(*x,values["physical"],"physical").cpu()
                predictions={"frozen_base":center,"physical":center+physical_delta}
                for arm in ARMS:
                    full=infer(*x,values[arm],arm).cpu()
                    delta=full-physical_delta
                    predictions[arm+"_conditional"]=center+delta
                    dot=(delta*e).mean((1,3,4))
                    ed=delta.square().mean((1,3,4))
                    ep=e.square().mean((1,3,4))
                    mixed=(delta*physical_delta).mean((1,3,4))
                    for row,d,g,b,j in zip(labels,dot.tolist(),ed.tolist(),ep.tolist(),mixed.tolist()):
                        tag=dict(domain=domain,fold=fold,regularization=reg,arm=arm,
                                 **{k:row[k] for k in ("file","origin","rate","boundary","group")})
                        for j0,(ab,norm,prior,cross) in enumerate(zip(d,g,b,j),1):
                            diagnostics.append(dict(tag,lead=j0,covariance=ab,energy=norm,
                                               error_energy=prior,cross_physical=cross,utility=2*ab-norm))
                scores=physical_rows(meta,predictions,0,0)
                for j0,z in enumerate(scores):
                    data.append(dict(z,modality=domain,regularization=reg,fold=fold,
                                      boundary=labels[j0//20%len(held)]["boundary"]))
    t=pd.DataFrame(data)
    a=pd.DataFrame(diagnostics)
    t.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    a.to_csv(OUT/"action_leads.csv.gz",index=False,compression=GZIP)
    test=[]
    for (domain,reg),d in t.groupby(["modality","regularization"]):
        z=d.groupby(["group","file","arm"]).mse.mean().unstack()
        assert len(z)==16
        for arm in ARMS:
            name=arm+"_conditional"
            for ref in ("frozen_base","deep_shift_conditional","physical_nonlinear_conditional"):
                if ref==name:
                    continue
                test.append(dict(domain=domain,regularization=reg,arm=arm,reference=ref,**boot(z[[name,ref]],gain)))
    summary=pd.DataFrame(test)
    summary.to_csv(OUT/"paired.csv",index=False)
    print(summary.query("regularization==0.03")[["domain","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),fits=sha_file(FIT/"receipt.json"),rows=len(t),
          actions=len(a),new_denoises=0,products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))


if __name__=="__main__":
    main()
