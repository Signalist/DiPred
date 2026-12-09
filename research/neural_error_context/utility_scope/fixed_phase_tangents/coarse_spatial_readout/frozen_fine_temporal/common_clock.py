"""Compare the same physical target frames of the two real forecast cadences."""

import pandas as pd
import torch

from fine_anchor import HERE, registered_inputs
from fit_phase import GZIP, save, trusted
from run_gradient_probe import TRANSFER, archive
from run_temporal import ANCHOR_NAME, OUT
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

DEST=HERE/"common_clock"
KEY=["scope","file","fold","group","boundary"]
ARMS=("convolution","convolution_misaligned","state_one","state_four",ANCHOR_NAME)


def verified_pairs():
    identity=trusted(TRANSFER,"registration.csv")
    truths=torch.load(archive(identity,"targets_file","targets_sha256"),map_location="cpu",weights_only=True)
    report=[]
    for fold in (0,1,2):
        measured,_,_,numerical,_=registered_inputs(fold)
        source,y,_=measured["held"]
        views={"measured_original":(source,y),
               **{k:(v,truths[f"{fold}/{k}"]) for k,v in numerical.items()}}
        for scope,(fields,target) in views.items():
            metadata=pd.DataFrame(fields["rows"])
            x=fields["x"]
            for (name,group,boundary),window in metadata.groupby(["file","group","boundary"]):
                unique=window.set_index("rate",verify_integrity=True)
                if not set(unique.index)=={1,2}:
                    continue
                ids=window.reset_index().set_index("rate")["index"]
                f,s=int(ids[1]),int(ids[2])
                if not torch.equal(x[f,:,-1],x[s,:,-1]):
                    raise ValueError("Same boundary refers to different observed velocity fields")
                if not torch.equal(target[f,:,1::2],target[s,:,:10]):
                    raise ValueError("Physical target times do not match")
                report.append(dict(scope=scope,file=name,fold=fold,group=group,boundary=boundary,matched_leads=10))
    output=pd.DataFrame(report)
    assert not output.duplicated(KEY).any()
    return output


def run():
    declaration=verified_pairs()
    original=OUT/"replication"
    rec=trusted(original,"physical_leads.csv.gz")
    data=pd.read_csv(original/"physical_leads.csv.gz",low_memory=False).query('checkpoint==384 and arm in @ARMS')
    edges=data.merge(declaration,on=KEY,validate="many_to_one")
    fast=edges.query("rate==1 and lead%2==0").copy()
    slow=edges.query("rate==2 and lead<=10").copy()
    fast["target_index"]=fast.lead//2
    slow["target_index"]=slow.lead
    longer=pd.concat((fast,slow),ignore_index=True)
    size=longer.groupby([*KEY,"rate","seed","arm"]).target_index.nunique()
    assert size.eq(10).all() and len(size)==len(declaration)*2*3*len(ARMS)
    full=longer.assign(first=longer.mse.where(longer.target_index.eq(1)),
                    early5=longer.mse.where(longer.target_index.le(5)),
                    late5=longer.mse.where(longer.target_index.ge(6)))
    rows=[]
    for (scope,rate),q in full.groupby(["scope","rate"]):
        for metric in ("mse","first","early5","late5"):
            views=files(q,["arm"],[metric])[metric].unstack("arm")
            for a,b in (("convolution","convolution_misaligned"),("convolution",ANCHOR_NAME),
                        ("state_one","convolution"),("state_four","convolution"),("state_four",ANCHOR_NAME)):
                rows.append(dict(scope=scope,rate=rate,metric=metric,arm=a,reference=b,**boot(views[[a,b]],gain)))
    summary=pd.DataFrame(rows)
    DEST.mkdir(exist_ok=True)
    declaration.to_csv(DEST/"verified_windows.csv",index=False)
    summary.to_csv(DEST/"paired.csv",index=False)
    full.to_csv(DEST/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(DEST,code=filestamp(__file__),protocol=filestamp(HERE/"COMMON_CLOCK_PROTOCOL.md"),
         verified_window_pairs=len(declaration),source=rec["products"]["physical_leads.csv.gz"],
         compared_lead_rows=len(full),shared_targets_verified_as_identical=True,
         new_native_denoises=0,new_confirmation_opened=0)
    print(summary.query('metric=="first" and reference=="convolution_misaligned"').to_string(index=False),flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    run()
