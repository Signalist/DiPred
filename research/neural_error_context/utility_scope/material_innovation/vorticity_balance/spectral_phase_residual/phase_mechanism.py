"""Measure phase-only amplitude and sign counterfactuals on actual fitted actions."""
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from fit_phase_residual import LOCK,OUT as PRIMARY,ROOT,STEPS,load_inputs
from free_phase_fit import OUT as FREE,new_inputs
from neural_phase import PhaseReadout,apply,forward
from phase_oracle import cut,grid
from phase_transform import action,band_scores,extend,from_positive,positive,rotate,spectrum
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from spectral_phase_data import load
from train_prefix import configure

OUT=ROOT/"mechanism"
ARMS=("native_phase","free_native")


@torch.no_grad()
def observe(model,data,y,physical_base):
    d,coef,z=forward(model,data,"native_phase")
    _,base,angle=data
    c=positive(base).to(torch.complex128)
    target=positive(spectrum(y.double()))
    k=coef.double()
    half=extend(k.abs()).unsqueeze(3)*angle.double()
    pos,neg=rotate(c,half),rotate(c,-half)
    pe=band_scores((target-pos).abs().square(),cut)
    ne=band_scores((target-neg).abs().square(),cut)
    weight=(pe-ne).abs()
    expected=torch.where(pe<=ne,1.,-1.)
    new=rotate(c,half*extend(expected).unsqueeze(3))
    optimal=grid(c,target,angle.double())
    scale=float(d.shape[1]*d.shape[2]*d.shape[3]*d.shape[4])
    e=y.double()-physical_base.double()
    variance=lambda v:v.square().mean((1,2,3,4))
    def risk(part):
        altered=from_positive(torch.zeros_like(base,dtype=torch.complex128),part-c)
        return variance(e-altered)
    origin=variance(e)
    actual=variance(e-d.double())
    atlas=action(base,angle,k.float(),"phase")
    assert (atlas-d).abs().max()<1e-6
    align=(2*e*d).mean((1,2,3,4))
    energy=variance(d.double())
    assert torch.allclose(origin-actual,align-energy,atol=1e-12,rtol=2e-8)
    hit=(((k.sign()==expected)*weight).sum((1,2,3)))/scale
    mass=weight.sum((1,2,3))/scale
    return torch.stack((origin,actual,risk(new),risk(optimal),align,energy,hit,mass),dim=1).cpu().tolist()


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    panels,_=load()
    load_inputs(panels)
    new_inputs(panels)
    models={"native_phase":PRIMARY/"screen","free_native":FREE}
    raw=[]
    labels=("base","actual","truth_sign","truth_grid","twice_alignment","energy","hits","mass")
    for fold,group in enumerate(FOLDS):
        for domain,p in panels.items():
            source,held=fold_arrays(p.rows,group)
            for split,all_ix in (("fit",source),("held",held)):
                for arm in ARMS:
                    root=models[arm]
                    name=f"{fold}_42_{arm}" if arm=="native_phase" else f"{fold}_{arm}"
                    folder=root/name
                    note=folder/"receipt.json"
                    assert sha_file(note)==read_json(root/"receipt.json")["fits"][name]
                    model_path=folder/f"step{STEPS[-1]}.pt"
                    record=read_json(note)
                    assert record["lock"]==sha_file(LOCK) and record["products"][model_path.name]==sha_file(model_path)
                    m=PhaseReadout(p.features[arm][0].shape[1]).cuda().eval()
                    m.load_state_dict(torch.load(model_path,map_location="cuda",weights_only=True))
                    for j in range(0,len(all_ix),4):
                        ix=all_ix[j:j+4]
                        z=tuple(u[ix] for u in p.features[arm])
                        values=observe(m,z,p.target[ix],p.base[ix])
                        for i,v in zip(ix,values):
                            keys={k:p.rows[i][k] for k in ("file","group","origin","rate")}
                            raw.append(dict(domain=domain,fold=fold,arm=arm,split=split,**keys,**dict(zip(labels,v))))
    table=pd.DataFrame(raw)
    assert len(table)==2*3*2*64
    table.to_csv(OUT/"windows.csv",index=False)
    result=[]
    for (domain,split,arm),v in table.groupby(["domain","split","arm"]):
        groups=v.groupby(["group","file"])[list(labels)].mean()
        assert len(groups)==16
        for other in ("actual","truth_sign","truth_grid"):
            result.append(dict(domain=domain,split=split,arm=arm,intervention=other,
                               alignment=groups.twice_alignment.mean(),energy=groups.energy.mean(),
                               weighted_sign_hit=groups.hits.mean()/groups.mass.mean(),
                               **boot(groups[[other,"base"]],gain)))
    t=pd.DataFrame(result)
    t.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(Path(__file__)),fits={k:sha_file(v/"receipt.json") for k,v in models.items()},
          rows=len(table),true_future_only_for_diagnostic=True,new_native_denoises=0,
          products={x.name:sha_file(x) for x in OUT.glob("*.csv")}))
    print(t.query('split=="held"')[["domain","arm","intervention","weighted_sign_hit","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
