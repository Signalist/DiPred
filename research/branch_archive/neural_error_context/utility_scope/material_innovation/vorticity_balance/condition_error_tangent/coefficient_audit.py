"""Measure signs and energy of the fitted condition response without refitting."""
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from block_utility import LocalCoefficient
from condition_issue import ROOT,load_tangents
from condition_readout import ARMS,load_panels
from dynamic_action import OUT as FIT,descriptors,directions,update
from episode_data import Support
from native_opportunity import center,tiles
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from scale_screen import binding
from train_prefix import configure

OUT=ROOT/"coefficient_audit"


def signs(batch,d,coefficient):
    truth=batch.target.double()-batch.anchor.double()
    e=center(truth)
    n=len(d)
    dot=(tiles(e)*tiles(d.double())).mean(-1).reshape(n,5,4,4,8).mean(2).unsqueeze(1)
    positive=coefficient.abs()*dot.sign()
    actual=update(d,coefficient).double()
    oracle=update(d,positive).double()
    axes=(1,2,3,4)
    baseline=truth.square().mean(axes)
    energy=actual.square().mean(axes)
    signed=2*(truth*actual).mean(axes)
    whole=(signed/(2*energy.clamp_min(1e-14))).clamp(0,1)
    a=(truth-actual).square().mean(axes)
    b=(truth-oracle).square().mean(axes)
    c=(truth-actual*whole.reshape(-1,1,1,1,1)).square().mean(axes)
    assert torch.allclose(baseline-a,signed-energy,atol=1e-12,rtol=0)
    magnitude=dot.abs()
    hit=(coefficient.sign()==dot.sign())*magnitude
    return torch.stack((baseline,a,b,c,signed,energy,hit.sum(axes),magnitude.sum(axes)),1)


@torch.no_grad()
def main():
    configure()
    torch.set_num_threads(4)
    blob,y,frozen=binding()
    expose=load_tangents()
    helper=Support()
    data=load_panels(blob,y,frozen,helper,expose)
    grand=read_json(FIT/"receipt.json")
    table=[]
    keys=("anchor_mse","actual_mse","truth_sign_mse","shrink_only_mse","twice_alignment","energy","hit_mass","signed_mass")
    for f,(_, (held,z)) in enumerate(data):
        _,take=fold_arrays(blob["rows"],FOLDS[f])
        transforms=directions(held,{arm:t[take].cuda() for arm,t in expose["fields"].items()})
        for arm in ARMS:
            folder=FIT/f"fold{f}_{arm}"
            note=folder/"receipt.json"
            path=folder/"model.pt"
            assert grand["fits"][folder.name]==sha_file(note) and read_json(note)["weights"]==sha_file(path)
            inputs=descriptors(z[arm],transforms[arm])
            m=LocalCoefficient(inputs.shape[1]).cuda().eval()
            m.load_state_dict(torch.load(path,map_location="cuda",weights_only=True))
            result=signs(held,transforms[arm],m(inputs))
            for row,v in zip(held.rows,result.cpu().tolist()):
                table.append(dict(arm=arm,**{k:row[k] for k in ("file","origin","rate","group")},**dict(zip(keys,v))))
    frame=pd.DataFrame(table)
    OUT.mkdir(exist_ok=True)
    frame.to_csv(OUT/"windows.csv",index=False)
    result=[]
    for rate,d in ((0,frame),*frame.groupby("rate")):
        for arm,z in d.groupby("arm"):
            files=z.groupby(["group","file"])[list(keys)].mean()
            assert len(files)==16
            for trial,base in (("actual_mse","anchor_mse"),("truth_sign_mse","actual_mse"),
                               ("shrink_only_mse","actual_mse"),("truth_sign_mse","anchor_mse")):
                result.append(dict(rate=rate,arm=arm,intervention=trial,reference=base,
                                   signed_hit=float(files.hit_mass.mean()/files.signed_mass.mean()),
                                   alignment=files.twice_alignment.mean(),energy=files.energy.mean(),
                                   **boot(files[[trial,base]],gain)))
    out=pd.DataFrame(result)
    out.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),fit=sha_file(FIT/"receipt.json"),
            probe_uses_true_future=True,rows=len(frame),native_denoises=0,
            products={p.name:sha_file(p) for p in OUT.glob("*.csv")}))
    print(out.query('arm=="aligned" and rate==0').to_string(index=False))


if __name__=="__main__":
    main()
