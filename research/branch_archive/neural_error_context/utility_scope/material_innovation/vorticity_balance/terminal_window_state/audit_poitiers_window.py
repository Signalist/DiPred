"""Test whether an already-used facility preserves useful window correspondence."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

from acquire_poitiers import CACHE,sha_file,write
from crosslead_hidden import fields_for,model_inputs
from fit_coverage import records
from fit_hidden import load,prediction
from fit_horizon_state import save_receipt
from fit_initial_seed import OUT as FIRST,prediction as first_point,restore as load_first
from fit_measured_scope import SEEDS,format_inputs,with_columns
from fit_medium_transfer import Panel
from fit_middle_coverage import OUT as DIRECT
import fit_operator
from initial_seed import features as first_features
from poitiers_panel import VELOCITY_RATIO
from regime_data import HISTORY
from replay_activity import build_features
from replay_hidden_poitiers import ARCHIVE,FOLD,capture,get_observed
from replay_horizon_external import model
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from score_components import checked
from score_external import GZIP
from terminal_inputs import SWAPS,order,substitute
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
PRIOR=ROOT.parent/"native_hidden_crosslead"
OUT=ROOT/"poitiers_window"
ARMS=("correct_window","same_file_other_window","same_boundary_other_file")


@torch.inference_mode()
def predictions(raw,feature,identity):
    x=raw["x"].cuda().contiguous()
    p,_=build_features(raw)
    h=torch.stack([raw["predictions"][str(s)]["strict_full"] for s in SEEDS]).mean(0).cuda()*VELOCITY_RATIO
    p["refs"]={"native":raw["shared"]["native"].cuda()*VELOCITY_RATIO,HISTORY:h}
    direct=model(DIRECT,FOLD,"mixed_direct_motion",fit_operator.restore)
    d=fit_operator.predict(direct,format_inputs(p,"motion"),list(range(len(x))),"solve_aligned").cuda()
    head=model(FIRST/"42",FOLD,"seed_signed",load_first)
    z=first_point(head,first_features(p,x,d,27890+FOLD),"seed_signed").cuda()
    roster=pd.DataFrame(raw["rows"]).assign(rate=2)
    p.update(rows=roster,x=x)
    target=Panel("poitiers",p,d,z)
    fields=fields_for(target,tuple(feature[k].to(x) for k in ("clean","hidden")))
    point=target.base().cpu()
    book=roster.assign(boundary=roster.origin)
    final={}
    weights={}
    donors=[]
    for seed in SEEDS:
        path=PRIOR/f"external_source/{seed}"
        freeze=read_json(path/"receipt.json")
        stats=path/"scales.pt"
        assert sha_file(stats)==freeze["scales"]
        moments=tuple(tuple(v.cuda() for v in t) for t in torch.load(stats,map_location="cpu",weights_only=True))
        head=path/"hidden_aligned"
        assert sha_file(head/"receipt.json")==freeze["fits"]["hidden_aligned"]
        weights[str(seed)]=sha_file(head/"step960.pt")
        q,packet=model_inputs(fields,moments)["hidden_aligned"]
        fixed=load(head,960)
        for variant in ARMS:
            if variant=="correct_window":
                h=packet
            else:
                who=order(book,variant,seed+FOLD)
                assert (who>=0).all()
                h,err=substitute(packet,who)
                donors.extend(dict(seed=seed,arm=variant,file=r.file,origin=r.origin,
                                   other_file=book.iloc[j].file,other_origin=int(book.iloc[j].origin),norm_error=err)
                              for j,r in zip(who,book.itertuples(index=False)))
            delta,_,_=prediction(fixed,(q,h),"hidden_aligned")
            assert not delta[:,:,0].any()
            final[(seed,variant)]=(point+delta)/VELOCITY_RATIO
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(donors).to_csv(OUT/"donors.csv",index=False)
    write(OUT/"issue.json",dict(code=sha_file(__file__),original_issuance=identity,weights=weights,
                               allowed_features="same archive, no renewed issuance",target_values_read=0))
    return final,point/VELOCITY_RATIO


def signed_utility(forecast,base,target,rows):
    mask=target.mask.unsqueeze(1).double()
    mass=mask.sum((1,2,3,4))*2
    q=read_json(OUT/"issue.json")
    assert q["target_values_read"]==0
    reference=target.target.double()-base.double()
    labelled=[]
    for (seed,arm),p in forecast.items():
        d=p.double()-base.double()
        count=mask.sum(2,keepdim=True).clamp_min(1)
        centers=[(v*mask).sum(2,keepdim=True)/count for v in (reference,d)]
        portions={"whole":(reference,d),"mean":tuple(v.expand_as(reference) for v in centers),
                  "demeaned":tuple(v-c for v,c in zip((reference,d),centers))}
        for part,(e,z) in portions.items():
            fields=(e.square(),2*e*z,z.square(),(e-z).square())
            norms=torch.stack([(v*mask).sum((1,2,3,4))/mass for v in fields],dim=1)
            torch.testing.assert_close(norms[:,0]-norms[:,1]+norms[:,2],norms[:,3],rtol=1e-12,atol=1e-12)
            labelled.extend(dict(file=meta["file"],origin=meta["origin"],seed=seed,arm=arm,region=part,
                                 baseline_mse=a,twice_alignment=b,energy=c,mse=f)
                            for meta,(a,b,c,f) in zip(rows,norms.tolist()))
    pd.DataFrame(labelled).to_csv(OUT/"signed_utility.csv.gz",index=False,compression=GZIP)


def run():
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    raw,tag,identity=get_observed()
    assert (PRIOR/"poitiers/capture.json").exists()
    f=capture(raw,tag,identity)
    solved,base=predictions(raw,f,identity)
    proof=read_json(ARCHIVE/"target.json")
    path=CACHE/f"{tag}-labels.pt"
    assert proof["labels"]==sha_file(path) and proof["issue"]==identity
    y=torch.load(path,map_location="cpu",weights_only=True)
    scored=SimpleNamespace(rows=raw["rows"],target=y["y"],mask=y["mask"])
    raw_scores=[]
    for (s,arm),forecast in solved.items():
        raw_scores.extend(dict(r,scope="poitiers_previously_used")
                          for r in records(scored,forecast,"poitiers_measured",arm,0,s))
    output=with_columns(pd.DataFrame(raw_scores))
    signed_utility(solved,base,scored,raw["rows"])
    earlier=checked(PRIOR/"poitiers","physical_leads.csv.gz").query("arm=='hidden_aligned_960'")
    cols=["file","origin","seed","lead"]
    linked=output.query("arm=='correct_window'").merge(earlier,on=cols,validate="one_to_one")
    assert len(linked)==len(earlier)
    assert (linked.mse_x-linked.mse_y).abs().max()<2e-8
    output.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    scores=[]
    for metric in ("mse","first","early5","late5","dynamic","mean_field","lag1","lag4"):
        v=output.groupby(["group","file","arm","seed"])[metric].mean().groupby(level=[0,1,2]).mean().unstack("arm")
        for c,l in ((ARMS[0],ARMS[1]),(ARMS[0],ARMS[2]),(ARMS[1],ARMS[2])):
            scores.append(dict(metric=metric,arm=c,reference=l,**boot(v[[c,l]],gain)))
    result=pd.DataFrame(scores)
    result.to_csv(OUT/"paired.csv",index=False)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),train_reference=sha_file(PRIOR/"poitiers/receipt.json"),
                 label=sha_file(ARCHIVE/"target.json"),new_native_denoises=0,new_confirmation_opened=0)
    print(result.query("metric=='mse'").round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
