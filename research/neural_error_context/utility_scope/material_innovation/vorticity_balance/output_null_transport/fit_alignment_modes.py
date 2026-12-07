"""Compare shared signed terminal directions with source variance and opposing directions."""
import argparse
from dataclasses import dataclass

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire_poitiers import sha_file,write
from capture_output_components import PatchArchive,RECORD,ROOT
from data_band import MatchedWindows
from episode_data import Support
from fit_direction_readout import FINE
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_patch import STEPS,build_frozen,fit_obs,infer,load,prepare,train
from hidden_cache import HiddenArchive,tensor_keys
from medium_matching import matched_ids,ordered_draws
from patch_readout import PatchReadout,fit_coordinates,stack
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUT=ROOT/"agreement"
RANK=8
ARMS=("shared_signed","high_response","opposing_signed","source_variance")


@dataclass
class SubspaceInput:
    base: object
    banks: dict

    @property
    def anchor(self):
        return self.base.anchor

    def __len__(self):
        return len(self.base)

    def view(self,selection,arm):
        q,_,s=self.base.view(selection,"null_residual")
        return q,self.banks[arm][selection],s


class RankReadout(PatchReadout):
    def __init__(self):
        super().__init__()
        self.patch[0]=nn.Conv2d(RANK,16,3,padding=1)


def cross(feature,risk,files):
    """Separate media and fit the within-original weighting before any validation."""
    n=len(feature)
    h=feature.flatten(2).double()
    e=risk.flatten(1,2).flatten(2).double()
    count=pd.Series(files).map(pd.Series(files).value_counts()).to_numpy()
    w=h.new_tensor(1./count)
    w=w/w.sum()
    hw=(h.mean(dim=2)*w[:,None]).sum(dim=0)
    ew=(e.mean(dim=2)*w[:,None]).sum(dim=0)
    h,e=h-hw[None,:,None],e-ew[None,:,None]
    cr=torch.einsum("ncp,ntp,n->ct",h,e,w)/h.shape[-1]
    cov=torch.einsum("ncp,ndp,n->cd",h,h,w)/h.shape[-1]
    power=torch.einsum("ntp,ntp,n->",e,e,w)/(e.shape[1]*e.shape[-1])
    assert n>0 and power>0
    return cr/power.sqrt(),cov


def shared(shape,rate):
    return torch.where((rate==1).view(-1,1,1,1,1),shape[:,:,1::2],shape[:,:,:10])


def fit_space(ca,cb,v):
    summed=ca@cb.mT
    signed=summed+summed.mT
    energy=ca@ca.mT+cb@cb.mT
    val,axes=torch.linalg.eigh(signed)
    outs={
        "shared_signed":axes[:,-RANK:],
        "opposing_signed":axes[:,:RANK],
        "high_response":torch.linalg.eigh(energy)[1][:,-RANK:],
        "source_variance":torch.linalg.eigh(v)[1][:,-RANK:],
    }
    return outs,val


def transform(x,mat):
    return torch.einsum("nchw,ck->nkhw",x,mat.to(x))


def format_rank(base,axes,gain):
    data=base.features["residual"]
    return SubspaceInput(base,{k:transform(data,b)/gain[k][None,:,None,None] for k,b in axes.items()})


def run(seed,steps):
    torch.backends.cuda.matmul.allow_tf32=False
    data,patch,old,helper=MatchedWindows(),PatchArchive(),HiddenArchive(),Support()
    here=OUT/f"{seed}_{steps}"
    here.mkdir(exist_ok=True,parents=True)
    config=here/"definition.json"
    spec=dict(code=sha_file(__file__),optimizer=sha_file(ROOT/"fit_patch.py"),native=sha_file(RECORD/"receipt.json"),
              fine=sha_file(FINE/"receipt.json"),source=data.provenance,seed=seed,updates=steps,rank=RANK,
              arms=list(ARMS),physical_dt_s=.04,risk_coordinates="10 exact shared future physical times after subtracting mean",
              source_crossproducts="centered original-weighted matrices, separate normalization by residual RMS")
    if not config.exists():
        write(config,spec)
    assert read_json(config)==spec
    raw,sign,statistics,fits,axes_refs=[],[],[],{},{}
    for f,_ in enumerate(FOLDS):
        a,b,targets,matches,_,cutoff,*_=data.fold(f)
        n=len(a.data["rows"])
        slots=matched_ids(matches,n)
        items=((a,slots["measured"]),(b,[j-n for j in slots["numerical"]]))
        observations=[fit_obs(p,ix,patch) for p,ix in items]
        base_coords=fit_coordinates({k:torch.cat([v[0][k] for v in observations]) for k in observations[0][0]},
                                    torch.cat([v[1] for v in observations]))
        fine,aux=build_frozen(f,cutoff,seed)
        z=[prepare(p,patch,old,base_coords,aux,fine,cutoff,helper,ix) for p,ix in items]
        source=[]
        for (p,ix),fields in zip(items,z):
            y=p.data["y"][ix]
            meta=p.data["rows"].iloc[ix].reset_index(drop=True)
            pairing=meta.assign(i=range(len(meta))).pivot(index=["file","boundary"],columns="rate",values="i")
            assert not pairing.isna().any().any()
            assert torch.equal(y[pairing[1].tolist(),:,1::2],y[pairing[2].tolist(),:,:10])
            risk=shared(F.avg_pool3d(y-fields.anchor,(1,4,4)),y.new_tensor(meta.rate.to_numpy()))
            risk=risk-risk.mean(dim=2,keepdim=True)
            h=fields.features["residual"]
            score,cov=cross(h,risk,meta.file.to_numpy())
            source.append((h,risk,meta,score,cov))
        axes,eigen=fit_space(source[0][3],source[1][3],(source[0][4]+source[1][4])*.5)
        groups=sorted(source[0][2].group.unique().tolist())
        assert groups==sorted(source[1][2].group.unique().tolist()) and len(groups)==8
        # Report whether a fitted signed direction persists across separate source Reynolds groups.
        for half in (0,1):
            ms,vs=[],[]
            for feat,risk,meta,_,_ in source:
                train_idx=meta.group.isin(groups[half::2]).to_numpy()
                ms.append(cross(feat[train_idx],risk[train_idx],meta.file.to_numpy()[train_idx]))
                vs.append(cross(feat[~train_idx],risk[~train_idx],meta.file.to_numpy()[~train_idx]))
            low,_=fit_space(ms[0][0],ms[1][0],(ms[0][1]+ms[1][1])*.5)
            for name,m in low.items():
                ma,mb=(m.mT@arr[0] for arr in ms)
                va,vb=(m.mT@arr[0] for arr in vs)
                combination=lambda p,q: float((p*q).sum()/(p.norm()*q.norm()).clamp_min(1e-10))
                statistics.append(dict(fold=f,fit_half=half,branch=name,train_fit=combination(ma,mb),
                                       alternate_fit=combination(va,vb),measured_repeat=combination(ma,va),
                                       numerical_repeat=combination(mb,vb)))
        joint=stack(*z)
        scale={k:transform(joint.features["residual"],m).square().mean((0,2,3)).sqrt().clamp_min(.03) for k,m in axes.items()}
        training=format_rank(joint,axes,scale)
        basis,conditional,spread=base_coords
        coordinate_path=here/f"subspace_{f}.pt"
        if not coordinate_path.exists():
            torch.save(dict(axes={k:x.cpu() for k,x in axes.items()},gain={k:x.cpu() for k,x in scale.items()},
                            pca={k:tuple(t.cpu() for t in v) for k,v in basis.items()},
                            filter=conditional.cpu(),rms=spread.cpu(),eigen=eigen.cpu()),coordinate_path)
        axes_refs[str(f)]=sha_file(coordinate_path)
        y=torch.cat([p.data["y"][ix] for p,ix in items])
        by_id={j:i for i,j in enumerate(slots["mixed"])}
        order=[[by_id[i] for i in g] for g in ordered_draws(matches,n,steps,seed+f)["mixed"]]
        seen={v for p,ix in items for v in tensor_keys(p.data["x"][ix])}
        held=[]
        for p in targets:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            u=format_rank(prepare(p,patch,old,base_coords,aux,fine,cutoff,helper),axes,scale)
            held.append((p,u))
            records(raw,p,f,"subspace_anchor",0,seed,u.anchor.cpu())
        for arm in ARMS:
            where=here/f"{f}/{arm}"
            where.mkdir(exist_ok=True,parents=True)
            torch.manual_seed(seed)
            train(where,RankReadout().cuda(),training,y,order,held,arm,seed,sha_file(config),False)
            fits[f"{f}/{arm}"]=sha_file(where/"receipt.json")
            for step in [v for v in STEPS if v<=steps]:
                net=load(where,step,RankReadout)
                for p,u in held:
                    adj=infer(net,u,arm).cpu()
                    pred=u.anchor.cpu()+adj
                    records(raw,p,f,arm,step,seed,pred)
                    signed_rows(sign,p,arm,"rank",f,seed,step,pred,adj)
            print("source-cross-validated terminal response",seed,f,arm,flush=True)
    out=with_columns(pd.DataFrame(raw))
    keys=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not out.duplicated(keys+["lead"]).any() and out.groupby(keys).lead.nunique().eq(20).all()
    out.to_csv(here/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(sign).to_csv(here/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(statistics).to_csv(here/"source_repeatability.csv",index=False)
    save_receipt(here,"receipt.json",definition=sha_file(config),spaces=axes_refs,fits=fits,updates=len(fits)*steps,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    parser.add_argument("--steps",type=int,choices=STEPS,default=480)
    args=parser.parse_args()
    configure()
    run(args.seed,args.steps)
