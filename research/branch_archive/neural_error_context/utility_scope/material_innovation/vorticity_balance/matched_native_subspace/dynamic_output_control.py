"""Hold window-mean decoding free while testing only the dynamic output coordinates."""
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file,write
from data_band import MatchedWindows
from episode_model import UNIT
from fit_episode import FITS,strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt,verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_output_coordinates import Case,Decoder,ROOT,STEPS,predict
from hidden_cache import HiddenArchive,RECORD,tensor_keys
from medium_matching import matched_ids
from observation_space import components,inputs,motion,source_covariance
from response_reliability import ResponseReliability
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ARMS=("structured","shifted")


class DynamicDecoder(Decoder):
    def forward(self,current,support,error,grades,q,mode):
        raw,*_=ResponseReliability.forward(self,current,support,error,grades,"response_parallel")
        a,b=raw.split(2,dim=1)
        m=(a+b).mean(dim=2,keepdim=True)/2**.5
        h,*_=components(motion(a),q)
        _,d,fine=components(motion(b),q)
        return m+h+d+fine


def fit(path,data,y,slots,arm,proof):
    checkpoint=path/"receipt.json"
    torch.manual_seed(42)
    net=DynamicDecoder().cuda()
    if checkpoint.is_file():
        result=verify(path)
        assert result["definition"]==proof
        return
    path.mkdir(exist_ok=True,parents=True)
    opt=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.001)
    rows=[]
    for i,ids in enumerate(slots,1):
        d=net(*data.view(ids,arm))
        value=data.anchor[ids]+d
        opt.zero_grad(set_to_none=True)
        error=(value-y[ids]).square()
        (error.mean()/UNIT**2).backward()
        grad=nn.utils.clip_grad_norm_(net.parameters(),.8)
        if i==1:
            assert torch.equal(value,data.anchor[ids])
        if i==2:
            assert net.decode[-1].weight.grad[:2].norm()>0 and net.decode[-1].weight.grad[2:].norm()>0
            assert net.visible[0].weight.grad.norm()>0
        opt.step()
        stats=(error.mean(),error[:,:,0].mean(),error[:,:,:5].mean(),error[:,:,-5:].mean(),
               d.square().mean(),d.mean(dim=2).square().mean(),grad)
        rows.append([i,*torch.stack(stats).detach().cpu().tolist()])
        if i in STEPS:
            torch.save(net.state_dict(),path/f"step{i}.pt")
    columns=("step","mse","first","early5","late5","correction_energy","mean_energy","gradient")
    pd.DataFrame(rows,columns=columns).to_csv(path/"train.csv",index=False)
    save_receipt(path,"receipt.json",definition=proof,updates=len(slots),
                 parameters=sum(p.numel() for p in net.parameters()),new_native_denoises=0,new_confirmation_opened=0)


def restore(path,step):
    filename=f"step{step}.pt"
    assert sha_file(path/filename)==read_json(path/"receipt.json")["products"][filename]
    net=DynamicDecoder().cuda().eval()
    net.load_state_dict(torch.load(path/filename,map_location="cpu",weights_only=True))
    return net


def run():
    old=FITS/"measured_prefix_42_480"
    paired=ROOT/"structured"/"measured_42"
    bank,archive=MatchedWindows(),HiddenArchive()
    out=ROOT/"dynamic_output"
    out.mkdir(exist_ok=True)
    note=out/"definition.json"
    identity=dict(code=sha_file(__file__),design=sha_file(paired/"receipt.json"),source=bank.provenance,
                  weights=sha_file(old/"receipt.json"),archive=sha_file(RECORD/"receipt.json"),arms=list(ARMS))
    if not note.exists():
        write(note,identity)
    assert read_json(note)==identity
    rows, utility, receipts=[],[],{}
    for fold in range(len(FOLDS)):
        p,_,held,match,_,cut,*_=bank.fold(fold)
        ids=matched_ids(match,len(p.data["rows"]))["measured"]
        ref,proxy=strategy("measured",fold,42,cut)
        x=inputs(p,ids)[2]
        files=p.data["rows"].iloc[ids].file
        cov=source_covariance([(x,x.new_tensor(1/files.map(files.value_counts()).to_numpy()))])
        train=Case.prepare(p,ids,archive,ref,proxy,cov)
        y=p.data["y"][ids]
        slots=read_json(old/str(fold)/"direct_moment"/"order.json")
        slots=slots+slots
        seen=set(tensor_keys(p.data["x"][ids]))
        test=[]
        for eval in held:
            assert seen.isdisjoint(tensor_keys(eval.data["x"]))
            z=Case.prepare(eval,slice(None),archive,ref,proxy,cov)
            test.append((eval,z))
            records(rows,eval,fold,"input_anchor",0,42,z.anchor.cpu())
        for arm in ARMS:
            loc=out/str(fold)/arm
            fit(loc,train,y,slots,arm,sha_file(note))
            receipts[f"{fold}/{arm}"]=sha_file(loc/"receipt.json")
            for step in STEPS:
                net=restore(loc,step)
                for eval,z in test:
                    d=predict(net,z,arm)
                    point=z.anchor.cpu()+d
                    label="dynamic_"+arm
                    records(rows,eval,fold,label,step,42,point)
                    signed_rows(utility,eval,label,"measured",fold,42,step,point,d)
            print("Unrestricted window mean and matched dynamic coordinates",fold,arm,flush=True)
    data=with_columns(pd.DataFrame(rows))
    key=["scope","file","boundary","rate","checkpoint","seed","arm"]
    assert not data.duplicated(key+["lead"]).any() and data.groupby(key).lead.nunique().eq(20).all()
    data.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",definition=sha_file(note),fits=receipts,updates=len(receipts)*960,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run()
