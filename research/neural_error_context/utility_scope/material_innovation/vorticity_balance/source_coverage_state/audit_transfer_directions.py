"""Separate bad residual directions from excessive update energy on the opened replay."""
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from clean_direct import load
from coverage_data import Banks
from episode_data import Support
import fit_coverage as core
from fit_balanced_replication import CONFIGS,SEEDS
from issue_balanced_replication import Context,device
from prepare_coverage import ROOT
from replay_balanced_development import OUT as REPLAY,ROLES,Native,frozen,registered,restored
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUT=ROOT/"replication_directions"
SLICES={"whole":slice(None),"first":slice(0,1),"early5":slice(0,5),"late5":slice(15,20)}
ARMS=("prior_balanced","prior_history_query","history_balanced")


@torch.inference_mode()
def measure(role,table,past,target,refs,models,history,helper):
    x=past.cuda().contiguous()
    y=target.cuda()
    rate=torch.tensor([r["rate"] for r in table],device="cuda")
    proxy=history(x,x[:,:,-1:].expand_as(x),rate)
    records=[]
    for arm in ARMS:
        anchor,query,_=CONFIGS[arm]
        base=refs[anchor].cuda()
        features=core.model_input(x,base,proxy,refs["native"].cuda() if query=="native" else proxy,rate,helper)
        r=y-base
        for seed in SEEDS:
            d=models[f"{seed}/{arm}"](*features,"parallel")[0]
            for segment,s in SLICES.items():
                e,h=r[:,:,s],d[:,:,s]
                mean=(1,2,3,4)
                data=torch.stack((e.square().mean(mean),(e*h).mean(mean),h.square().mean(mean),(e-h).square().mean(mean)),1).cpu().tolist()
                for row,(risk,dot,energy,mse) in zip(table,data):
                    records.append(dict(role=role,domain=row["domain"],file=row["file"],origin=row["origin"],rate=row["rate"],member=row["member"],
                                        cluster=str(row["group"]) if role=="ntnu" else row["file"],arm=arm,seed=seed,segment=segment,
                                        baseline=risk,dot=dot,energy=energy,mse=mse))
    return records


@torch.inference_mode()
def main():
    configure()
    device()
    OUT.mkdir(exist_ok=True)
    models,proof=frozen()
    lock=read_json(REPLAY/"definition.json")
    assert proof==lock["weights"]
    lineage=pd.read_csv(REPLAY/"lineage.csv",dtype={"file":str}).query("included")
    accepted=set(zip(lineage.role,lineage.domain,lineage.file,lineage.origin,lineage.member))
    helper=Support()
    proxy=load(core.PURE)
    pool=Banks()
    records=[]
    for role,(frame,raw,ref) in pool.panels.items():
        for i in range(0,len(frame),8):
            s=slice(i,i+8)
            records.extend(measure(role,frame.iloc[s].to_dict("records"),raw["x"][s],raw["y"][s],
                                   {k:v[s] for k,v in ref.items()},models,proxy,helper))
    context=Context()
    native=Native()
    simple=restored("simple_fit",42)
    for role in ROLES:
        for x,y,meta,refs in registered(role,context,native,simple):
            keep=[i for i,r in enumerate(meta) if (role,r["domain"],r["file"],r["origin"],r["member"]) in accepted]
            if keep:
                records.extend(measure(role,[meta[i] for i in keep],x[keep],y[keep],{k:v[keep] for k,v in refs.items()},models,proxy,helper))
    q=pd.DataFrame(records)
    assert ((q.baseline-q.mse-2*q["dot"]+q.energy).abs()<3e-7).all()
    assert len(q.query("role in @ROLES"))==len(accepted)*len(ARMS)*len(SLICES)*len(SEEDS)
    src=q.query("role=='train' & segment=='whole'").groupby(["arm","seed","domain","rate","file"])[["dot","energy"]].mean()
    src=src.groupby(level=[0,1,2,3]).mean().groupby(level=[0,1,2]).mean().groupby(level=[0,1]).mean()
    src["alpha"]=(src["dot"]/src.energy).clip(0,1)
    q=q.merge(src.alpha,on=["arm","seed"],validate="many_to_one")
    ratio=q["dot"]/q.energy.clip(lower=1e-20)
    ora=ratio.clip(0,1)
    signed=ratio.clip(-1,1)
    q["fit_constant_utility"]=2*q.alpha*q["dot"]-q.alpha.pow(2)*q.energy
    q["oracle_positive_utility"]=2*ora*q["dot"]-ora.pow(2)*q.energy
    q["oracle_signed_utility"]=2*signed*q["dot"]-signed.pow(2)*q.energy
    q["direction_wrong"]=q["dot"].lt(0).astype(float)
    q.to_csv(OUT/"windows.csv.gz",index=False,compression=GZIP)
    fields=["baseline","dot","energy","mse","fit_constant_utility","oracle_positive_utility","oracle_signed_utility","direction_wrong"]
    indices=["role","domain","segment","arm"]
    group=q.groupby([*indices,"cluster","file","rate"])[fields].mean().groupby(level=[0,1,2,3,4,5]).mean()
    stat=group.groupby(level=[0,1,2,3,4]).mean().groupby(level=[0,1,2,3]).mean()
    stat=stat.assign(actual_pct=100*(1-stat.mse/stat.baseline),twice_alignment_pct=200*stat["dot"]/stat.baseline,
                     energy_pct=100*stat.energy/stat.baseline,fit_constant_pct=100*stat.fit_constant_utility/stat.baseline,
                     oracle_positive_pct=100*stat.oracle_positive_utility/stat.baseline,oracle_signed_pct=100*stat.oracle_signed_utility/stat.baseline)
    stat.to_csv(OUT/"summary.csv")
    src.to_csv(OUT/"training_only_coefficients.csv")
    write(OUT/"receipt.json",dict(code=sha_file(__file__),replay=sha_file(REPLAY/"receipt.json"),new_native_denoises=0,
          fixed_coefficient_fit="source training only",oracle_used_for_scoring_diagnosis_only=True,rows=len(q),
          products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))
    print(stat.reset_index().query("segment=='whole' & arm=='prior_balanced'")[["role","domain","actual_pct",
          "twice_alignment_pct","energy_pct","fit_constant_pct","oracle_positive_pct","oracle_signed_pct"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
