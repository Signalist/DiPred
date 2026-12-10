"""Score common-time transport using exactly paired actual observation cutoffs."""
import pandas as pd
import torch

from acquire_poitiers import sha_file
from capture_output_components import PatchArchive,RECORD,ROOT
from data_band import MatchedWindows
from episode_data import Support
from fit_horizon_state import save_receipt,verify
from fit_motion_patch import ARMS,MotionInputs,OUT,TransportPatch,infer,motion
from fit_patch import build_frozen,load,prepare
from hidden_cache import HiddenArchive
from learn_observed_motion import OUT as MOTION,load as motion_load
from run_innovations import read_json
from train_prefix import configure

FINAL=ROOT/"common_phase"
SEED=42


def as_device(payload):
    bases,w,s=payload
    return ({q:tuple(x.cuda() for x in v) for q,v in bases.items()},w.cuda(),s.cuda())


def overlap_rows(rows,p,fold,key,anchor,extra,real,arm):
    r=real-anchor
    first,current=anchor[:,0],anchor[:,1]
    d,e=extra[:,0],extra[:,1]
    rf,rs=r[:,0],r[:,1]
    diff=(first-current)
    sample=(r.square().mean((1,2,4,5)),(r-extra).square().mean((1,2,4,5)),
            extra.square().mean((1,2,4,5)),(2*r*extra).mean((1,2,4,5)),
            (d-e).square().mean((1,3,4)),((first+d)-(current+e)).square().mean((1,3,4)),
            diff.square().mean((1,3,4)),(rf-e).square().mean((1,3,4)),(rs-d).square().mean((1,3,4)))
    for k,stat in zip(key,torch.stack(sample,dim=2).cpu().tolist()):
        for t,v in enumerate(stat,1):
            rows.append(dict(fold=fold,scope=p.scope,file=k[0],boundary=int(k[1]),arm=arm,time_index=t,seconds=.04*t,
                             base_mse=v[0],updated_mse=v[1],energy=v[2],twice_alignment=v[3],
                             cross_clock_increment_difference=v[4],cross_clock_forecast_difference=v[5],
                             baseline_cross_clock_difference=v[6],offline_fast_with_slow_increment=v[7],
                             offline_slow_with_fast_increment=v[8]))


def run():
    torch.backends.cuda.matmul.allow_tf32=False
    data,patch,old,helper=MatchedWindows(),PatchArchive(),HiddenArchive(),Support()
    source=OUT/f"{SEED}_480"
    bundle=verify(source)
    rows=[]
    for f in range(3):
        _,_,targets,_,_,cutoff,*_=data.fold(f)
        fine,prefix=build_frozen(f,cutoff,SEED)
        space=source/f"coordinates_{f}.pt"
        assert sha_file(space)==bundle["coordinates"][str(f)]
        coords=as_device(torch.load(space,map_location="cpu",weights_only=True))
        flow=motion_load(MOTION/str(SEED)/str(f))
        models={}
        for arm in ARMS:
            q=source/f"{f}/{arm}"
            assert sha_file(q/"receipt.json")==bundle["fits"][f"{f}/{arm}"]
            models[arm]=load(q,480,TransportPatch)
        for p in targets:
            z=MotionInputs(prepare(p,patch,old,coords,prefix,fine,cutoff,helper),motion(flow,p,slice(None)))
            roster=p.data["rows"].reset_index(drop=True).assign(i=range(len(z))).pivot(index=["file","boundary"],columns="rate",values="i")
            assert not roster.isna().any().any()
            i,j=roster[1].tolist(),roster[2].tolist()
            x,y=p.data["x"],p.data["y"]
            assert torch.equal(x[i,:,1::2],x[j,:,-10:])
            assert torch.equal(y[i,:,1::2],y[j,:,:10])
            target=torch.stack((y[i,:,1::2],y[j,:,:10]),dim=1)
            anchor=torch.stack((z.anchor[i,:,1::2],z.anchor[j,:,:10]),dim=1)
            for arm,model in models.items():
                d=infer(model,z,arm)
                pair=torch.stack((d[i,:,1::2],d[j,:,:10]),dim=1)
                overlap_rows(rows,p,f,roster.index,anchor,pair,target,arm)
        print("actual paired physical times",f,flush=True)
    FINAL.mkdir(exist_ok=True)
    raw=pd.DataFrame(rows)
    terms=[v for v in raw if "mse" in v or "difference" in v or "alignment" in v or v=="energy" or "increment" in v]
    raw.to_csv(FINAL/"scope_windows.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    key=["scope","arm","time_index"]
    stat=raw.groupby(key+["file"])[terms].mean().groupby(level=key).mean()
    overall=stat.groupby(level=key[:-1]).mean()
    overall.assign(risk_drop_pct=100*(1-overall.updated_mse/overall.base_mse)).to_csv(FINAL/"summary.csv")
    stat.to_csv(FINAL/"shared_leads.csv")
    save_receipt(FINAL,"receipt.json",code=sha_file(__file__),one_archived_native_per_cadence=True,
                 fit_source=sha_file(source/"receipt.json"),captured=sha_file(RECORD/"receipt.json"),
                 matching_obs_frames=10,matching_target_frames=10,cross_cadence_swap_offline_only=True,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    configure()
    run()
