"""Measure the two learned terms while holding the trained weights fixed."""
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from condition_issue import load_tangents
from episode_data import Support
from issue_history_response import ROOT, load_responses
from learn_response import CHECKPOINTS, OUT as MODELS, Readout, action, design, patches
from load_signal import measured_fold
from response_geometry import fields
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from scale_screen import binding
from train_prefix import configure

OUT = ROOT / "axis"


@torch.no_grad()
def changes(model, z, v, b):
    coefficients=model(z).unsqueeze(2)
    actual=coefficients.double().squeeze(2).flatten(-2)
    direction=torch.stack([patches(v[:,i].double()) for i in range(2)],dim=1)
    error=b.target.double()-b.anchor.double()
    truth=patches(error).unsqueeze(1)
    dot=(truth*direction).mean(-1)
    energy=direction.square().mean(-1)
    hit=(actual.sign()==dot.sign())*dot.abs()
    oracle_sign=actual.abs()*dot.sign()
    constrained=(actual.sign()*dot/energy.clamp_min(1e-12)).clamp(0,1)*actual.sign()
    net=lambda a: (2*a*dot-a.square()*energy).mean((2,3))
    actual_net=net(actual)
    reconstructed=action(v,coefficients).double()
    base=error.square().mean((1,2,3,4))
    final=(error-reconstructed).square().mean((1,2,3,4))
    assert torch.allclose(base-final,actual_net.sum(1),atol=1e-11,rtol=1e-6)
    axes=torch.stack((actual_net,net(oracle_sign),net(constrained),hit.mean((2,3)),dot.abs().mean((2,3)),
                      (2*actual*dot).mean((2,3)),(actual.square()*energy).mean((2,3))),dim=-1)
    return torch.cat((base[:,None,None].expand(-1,2,-1), axes),dim=-1)


@torch.no_grad()
def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    blob,y,previous=binding()
    h,n=load_responses(),load_tangents()
    helper=Support()
    assert blob["rows"]==h["rows"]==n["rows"]
    score=[]
    lock=read_json(MODELS/"receipt.json")
    for f,g in enumerate(FOLDS):
        fitted,held=fold_arrays(blob["rows"],g)
        for part,take in (("fit",fitted),("held",held)):
            q=measured_fold(blob,y,previous,f,42,True,part)
            bank=fields(q,n["fields"]["aligned"][take].cuda(),{k:h[k][take].cuda() for k in ("strong_history","upstream_history")})
            for arm,(z,d) in design(q,bank,helper).items():
                folder=MODELS/f"fold{f}_{arm}"
                note=folder/"receipt.json"
                assert lock["fits"][folder.name]==sha_file(note)
                path=folder/f"step{CHECKPOINTS[-1]}.pt"
                assert read_json(note)["products"][path.name]==sha_file(path)
                m=Readout(z.shape[1]).cuda().eval()
                m.load_state_dict(torch.load(path,map_location="cuda",weights_only=True))
                values=changes(m,z,d,q).cpu().tolist()
                for row, data in zip(q.rows,values):
                    for axis, response in zip(("common_history","added_response"),data):
                        names=("base","actual_net","truth_sign_net","truth_amplitude_net","hit","mass","alignment","energy")
                        score.append(dict(part=part,fold=f,arm=arm,axis=axis,**{k:row[k] for k in ("file","origin","rate","group")},
                                          **dict(zip(names,response))))
    raw=pd.DataFrame(score)
    raw.to_csv(OUT/"windows.csv",index=False)
    summary=[]
    for (part,arm,axis),q in raw.groupby(["part","arm","axis"]):
        pairs=q.groupby(["group","file"])[list(names)].mean()
        for tag in ("actual_net","truth_sign_net","truth_amplitude_net"):
            comparison=pairs.assign(counterfactual=pairs.base-pairs[tag])
            summary.append(dict(part=part,arm=arm,axis=axis,intervention=tag,weighted_sign_hit=pairs.hit.mean()/pairs.mass.mean(),
                                **boot(comparison[["counterfactual","base"]],gain)))
    out=pd.DataFrame(summary)
    out.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),fits=sha_file(MODELS/"receipt.json"),rows=len(raw),
          future_truth_used_for_audit_only=True,new_native_denoises=0,
          products={p.name:sha_file(p) for p in OUT.glob("*.csv")}))
    print(out.query('arm=="native_response"')[["part","axis","intervention","weighted_sign_hit","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__ == "__main__":
    main()
