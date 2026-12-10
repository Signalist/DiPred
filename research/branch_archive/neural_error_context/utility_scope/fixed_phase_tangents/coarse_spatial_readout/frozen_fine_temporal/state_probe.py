"""Read held and source latent representations from the actual fitted temporal model."""

import pandas as pd
import torch
from torch.nn import functional as F

from fine_anchor import HERE, registered_inputs
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from gradient_features import detail
from hidden_resolution import block_mean, grow
from residual_availability import RIDGE, moments, previous
from run_gradient_probe import TRANSFER, archive, point_scores, weights
from run_temporal import OUT, designs, fitted_model
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

WHERE=HERE/"state_probe"
CONTROLS=("previous_features","previous_state","unsigned_state","misaligned_state")


def representations(model,ready):
    q,center,scale=ready
    q=q["aligned"]
    state_parts,given_parts=[],[]
    for r,a,s in zip(q.split(12),center.split(12),scale.split(12)):
        local=F.silu(model.spatial(r))
        full=model.window(local.movedim(2,-1)).movedim(-1,2)
        given_parts.append(F.silu(local+full))
        _,z=model(r,a,s,"state_four")
        state_parts.append(z)
    a=torch.cat(given_parts)
    one=previous(torch.cat(state_parts))
    inputs=[previous(a),one,one.abs(),one.roll(5,dims=2)]
    torch.testing.assert_close(one.square().sum((1,2,3,4)),inputs[-1].square().sum((1,2,3,4)),
                               rtol=3e-6,atol=2e-7)
    encoded={}
    for mode,extension in zip(CONTROLS,inputs):
        volume=torch.cat((a,extension),1)
        encoded[mode]=volume-block_mean(volume)
    return encoded


def readout(features, center, target, scale, files_):
    sums={}
    w=torch.cat([weights(x) for x in files_])
    for offset in range(0,len(center),12):
        at=slice(offset,offset+12)
        y=detail((target[at].cuda()-center[at])/scale[at])
        for name,value in features.items():
            a,b=moments(value[at],y,scale[at],w[at])
            if name in sums:
                sums[name][0].add_(a)
                sums[name][1].add_(b)
            else:
                sums[name]=(a,b)
    return {name:torch.linalg.solve(a+RIDGE*a.diag().mean()*torch.eye(len(a),device=a.device),b).T.float().cpu()
            for name,(a,b) in sums.items()}


def run():
    setup()
    torch.set_num_threads(4)
    WHERE.mkdir(exist_ok=True)
    book=trusted(TRANSFER,"registration.csv")
    numericals=archive(book,"targets_file","targets_sha256")
    tuning=42
    models={}
    for j in (0,1,2):
        source,_,target,_=designs(j)
        measured,source_n,*_=registered_inputs(j)
        head=OUT/str(tuning)/str(j)/"state_four"/"step384.pt"
        state=fitted_model(head)
        features=representations(state,source)
        coeff=readout(features,source[1],target,source[2],(measured["fitting"][0]["rows"],source_n["rows"]))
        folder=WHERE/str(j)
        folder.mkdir(exist_ok=True)
        torch.save(coeff,folder/"probe.pt")
        save(folder,recurrent_weight=filestamp(head),source_windows=len(target),ridge=RIDGE,
             dimensions=int(next(iter(coeff.values())).shape[1]))
        models[j]=coeff
        print("Source fitted state probes",j,flush=True)
    reference=torch.load(numericals,map_location="cpu",weights_only=True)
    rows=[]
    for j,coeff in models.items():
        _,held,_,_=designs(j)
        m,_,_,p,_=registered_inputs(j)
        fitted=fitted_model(OUT/str(tuning)/str(j)/"state_four"/"step384.pt")
        for scope,q in held.items():
            if scope=="measured_original":
                record,truth,_=m["held"]
            else:
                record,truth=p[scope],reference[f"{j}/{scope}"]
            x,anchor,scale=q
            hidden=representations(fitted,q)
            forecast={"frozen_fine":anchor.cpu()}
            for k,v in coeff.items():
                delta=torch.einsum("oc,ncthw->nothw",v.to(anchor),hidden[k])
                forecast[k]=(anchor+grow(delta-block_mean(delta),2)*scale).cpu()
            rows.append(point_scores(record,truth,forecast["frozen_fine"],forecast,scope,j))
    table=pd.concat(rows,ignore_index=True)
    table=table.assign(first=table.mse.where(table.lead.eq(1)),early5=table.mse.where(table.lead.le(5)),
                       late5=table.mse.where(table.lead.ge(16)))
    table.to_csv(WHERE/"physical_leads.csv.gz",index=False,compression=GZIP)
    data=[]
    metrics=("mse","first","early5","late5","dynamic","lag1","lag4")
    for scope,group in table.groupby("scope"):
        strata=files(group,["arm"],metrics)
        for m in metrics:
            z=strata[m].unstack("arm")
            for arm in CONTROLS:
                for b in ("frozen_fine","previous_features","misaligned_state"):
                    if arm!=b:
                        data.append(dict(scope=scope,metric=m,arm=arm,reference=b,**boot(z[[arm,b]],gain)))
    rates=pd.DataFrame(data)
    rates.to_csv(WHERE/"paired.csv",index=False)
    save(WHERE,protocol=filestamp(HERE/"STATE_PROBE_PROTOCOL.md"),code=filestamp(__file__),seed=tuning,
         readouts=3*len(CONTROLS),new_native_denoises=0,new_confirmation_opened=0)
    print(rates.query('metric=="mse" and arm=="previous_state"')[["scope","reference","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    with torch.inference_mode():
        run()
