"""Refit only the local sign logit while freezing the action amplitude and free field."""
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire_poitiers import sha_file
from action_model import ActionMatcher,MODES,alignment,directional_loss
from data_band import MatchedWindows
from direction_utility import expand,tile
from episode_model import UNIT
from fit_action import AUX,make
from fit_episode import FITS,strategy
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive,RECORD,tensor_keys
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT=Path(__file__).resolve().parent


@torch.no_grad()
def read_state(model,u):
    hidden,outputs=[],[]
    def keep(_,args):
        hidden.append(F.avg_pool3d(args[0],(4,2,2)))
    hook=model.action[-1].register_forward_pre_hook(keep)
    try:
        for ix in torch.arange(len(u)).split(6):
            outputs.append(model(*u.view(ix,"action_point")))
    finally:
        hook.remove()
    full,_,outside,sign,radius=(torch.cat(v) for v in zip(*outputs))
    return torch.cat(hidden),u.anchor+outside,sign,radius.sigmoid(),u.anchor+full


def head(model):
    output=nn.Conv3d(12,1,1).cuda()
    with torch.no_grad():
        output.weight.copy_(model.action[-1].weight[:1])
        output.bias.copy_(model.action[-1].bias[:1])
    return output


def run():
    torch.backends.cuda.matmul.allow_tf32=False
    bank,archive=MatchedWindows(),HiddenArchive()
    original=ROOT/"action"/"measured_42"
    source=FITS/"measured_prefix_42_480"
    out=ROOT/"isolated_sign"
    out.mkdir(exist_ok=True)
    rows,log,proof=[],[],{}
    for fold,_ in enumerate(FOLDS):
        a,_,targets,match,_,cutoff,*_=bank.fold(fold)
        ix=matched_ids(match,len(a.data["rows"]))["measured"]
        anchor,proxy=strategy("measured",fold,42,cutoff)
        u=make(a,ix,archive,anchor,proxy)
        folder=original/str(fold)/"action_point"
        path=folder/"step480.pt"
        assert sha_file(path)==read_json(folder/"receipt.json")["products"][path.name]
        assert sha_file(folder/"receipt.json")==read_json(original/"receipt.json")["fits"][f"{fold}/action_point"]
        model=ActionMatcher().cuda().eval()
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        z,center,sign,amp,direct=read_state(model,u)
        torch.testing.assert_close(head(model)(z),sign,rtol=1e-5,atol=1e-6)
        energy=tile(u.native_direction.square().mean(1,keepdim=True))
        error=a.data["y"][ix]-center
        dot=alignment(error,u.native_direction)
        loss=tile(error.square().mean(1,keepdim=True))
        held=[]
        used={h for h in tensor_keys(a.data["x"][ix])}
        for p in targets:
            assert used.isdisjoint(tensor_keys(p.data["x"]))
            train=make(p,slice(None),archive,anchor,proxy)
            new,base,_,amp_hold,point=read_state(model,train)
            held.append((p,train,new,base,amp_hold))
            records(rows,p,fold,"same_point_action",0,42,point.cpu())
        draws=read_json(source/str(fold)/"direct_moment"/"order.json")[:240]
        for arm in MODES:
            net=head(model)
            opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
            for step,j in enumerate(draws,1):
                z_score=net(z[j])
                coeff=z_score.tanh()*amp[j]
                point_loss=(loss[j]-2*coeff*dot[j]+coeff.square()*energy[j]).mean()
                sig=directional_loss(z_score,dot[j],arm)
                value=point_loss/UNIT**2+(0. if arm=="action_point" else AUX)*sig
                opt.zero_grad(set_to_none=True)
                value.backward()
                grad=nn.utils.clip_grad_norm_(net.parameters(),.8)
                assert grad>0 and torch.isfinite(grad)
                opt.step()
                log.append(dict(fold=fold,arm=arm,step=step,mse=point_loss.item(),sign_loss=sig.item(),
                                gradient=grad.item()))
                if step in (120,240):
                    with torch.no_grad():
                        k=out/f"{fold}_{arm}_{step}.pt"
                        torch.save(net.state_dict(),k)
                        proof[k.name]=sha_file(k)
                        for p,x,f,b,m in held:
                            d=expand(net(f).tanh()*m)*x.native_direction
                            records(rows,p,fold,f"isolated_{arm}",step,42,(b+d).cpu())
        print("amplitude and free field fixed, only thirteen sign parameters refit",fold,flush=True)
    with_columns(pd.DataFrame(rows)).to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(log).to_csv(out/"train.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),source=bank.provenance,native=sha_file(RECORD/"receipt.json"),
                 point_weights=sha_file(original/"receipt.json"),matched_updates=sha_file(source/"receipt.json"),
                 weights=proof,parameters=13,updates=len(log),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    configure()
    run()
