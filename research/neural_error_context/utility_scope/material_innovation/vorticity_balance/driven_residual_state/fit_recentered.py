"""Evaluate a shared level-plus-discrepancy state in the same held physical windows."""

from fit_driven import BASE, OUT, ROOT, evaluation_inputs, losses, training_inputs

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file
from boundary_edges import Fold
from data_band import MatchedWindows
from driven_state import WIDTH, DrivenState, predict
from edge_state import expand
from episode_model import UNIT
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import HiddenArchive
from physical_fields import SCOPES
from physical_scores import fit_scores
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

RUN = ROOT / "recentered"
MODES = ("driven_recurrent", "matched_parallel")
STEPS = (120, 240)


class RecenteredState(DrivenState):
    def __init__(self):
        super().__init__()
        self.level = nn.Conv3d(WIDTH, WIDTH, 1)

    def forward(self, data, ids, arm):
        drive, prefix, seed = self.condition(data, ids, arm)
        level = self.level(drive).tanh()
        previous_level = torch.cat((seed.unsqueeze(2), level[:, :, :-1]), dim=2)
        if arm == "matched_parallel":
            n, c, t, h, w = drive.shape
            memory = (prefix-previous_level).transpose(1, 2).reshape(n*t, c, h, w)
            current = drive.transpose(1, 2).reshape(n*t, c, h, w)
            step, gate = self.update(memory, current)
            step, gate = (x.reshape(n,t,c,h,w).transpose(1,2) for x in (step,gate))
        else:
            prev = seed
            result, gates = [], []
            for current, center, old in zip(drive.unbind(2), level.unbind(2), previous_level.unbind(2)):
                offset, mix = self.update(prev-old, current)
                prev = center+offset
                result.append(offset)
                gates.append(mix)
            step,gate = torch.stack(result,dim=2),torch.stack(gates,dim=2)
        state = level+step
        delta = UNIT*expand(self.decoder(torch.cat((drive,state),dim=1)))
        return data.anchor[ids]+delta,delta,state,gate


def fit(path, data, y, order, held, arm, binding):
    if (path/"receipt.json").exists():
        assert verify(path)["binding"] == binding
        return
    path.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(42)
    net = RecenteredState().cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.001)
    monitor, validation = [], []
    for step, slots in enumerate(order,1):
        i = torch.as_tensor(slots,device=y.device)
        p,d,z,gate = net(data,i,arm)
        m = losses(p,y[i])
        opt.zero_grad(set_to_none=True)
        (m[0]/UNIT**2).backward()
        gradient = torch.nn.utils.clip_grad_norm_(net.parameters(),.8)
        grads = [w.weight.grad.norm() for w in (net.decoder[-1],net.level,net.transition,net.initial,net.support_value)]
        if step==1:
            assert torch.equal(p,data.anchor[i]) and bool(grads[0]>0)
        if step==2:
            assert bool(min(grads)>0)
        opt.step()
        monitor.append((step,*torch.stack((*m,d.square().mean(),z.var(unbiased=False),gate.mean(),
                                           gradient,*grads)).detach().cpu().tolist()))
        if step in STEPS:
            torch.save(net.state_dict(),path/f"step{step}.pt")
        if step%40==0:
            for panel,view in held:
                p = predict(net,view,arm)[0]
                lead = (p-panel.data["y"]).square().mean((1,3,4)).cpu().numpy()
                mean = pd.DataFrame(lead).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                validation.append((step,panel.scope,mean.mean(),mean.iloc[0],mean.iloc[:5].mean(),mean.iloc[-5:].mean()))
    columns = ["step","mse","first","early5","late5","energy","state_variance","gate","gradient","readout_grad",
               "level_grad","transition_grad","initial_grad","support_grad"]
    assert np.isfinite(monitor).all()
    pd.DataFrame(monitor,columns=columns).to_csv(path/"train.csv",index=False)
    pd.DataFrame(validation,columns=["step","scope","mse","first","early5","late5"]).to_csv(
        path/"validation.csv",index=False)
    save_receipt(path,"receipt.json",binding=binding,arm=arm,params=sum(p.numel() for p in net.parameters()),
                 updates=len(order),new_native_denoises=0)


def restore(path, step):
    x = path/f"step{step}.pt"
    assert sha_file(x) == verify(path)["products"][x.name]
    head = RecenteredState().cuda().eval()
    head.load_state_dict(torch.load(x,map_location="cpu",weights_only=True))
    return head


def run():
    RUN.mkdir(exist_ok=True)
    dataset, archive = MatchedWindows(),HiddenArchive()
    cfg = tuple(map(verify,(COVERAGE,BASIS,EXPERTS,AUX)))
    refs,_ = reference_receipts()
    coeff = weights()
    original = OUT/"42_240"
    known = checked(original,"physical_leads.csv.gz")
    seeded = checked(original,"draws.csv.gz")
    binding = dict(code=sha_file(__file__),protocol=sha_file(ROOT/"RECENTER_PROTOCOL.md"),
                   parent=sha_file(original/"receipt.json"),diagnostic=sha_file(ROOT/"accumulation"/"receipt.json"))
    points, fits = [],{}
    for fold in range(len(FOLDS)):
        bank = Fold(fold,dataset.fold(fold))
        item,y,order,held = batches(bank,archive,fold,*cfg[:3])
        f = FrozenReference(fold,refs)
        short = auxiliary(fold,cfg[3])["forward"]
        source,_ = training_inputs(bank,fold,archive,item,y,f.replay(item)[1],coeff,short)
        train = order[:STEPS[-1]]
        np.testing.assert_array_equal(np.asarray(train).flatten(),seeded[seeded.fold.eq(fold)].slot)
        checks = []
        for panel, features, p in held:
            if panel.scope not in SCOPES:
                continue
            expert = p if panel.scope==SCOPES[0] else f.replay(features)[1]
            field,_,_ = evaluation_inputs(panel,features,fold,expert,coeff,archive,short)
            records(points,panel,fold,BASE,0,42,field.anchor.cpu())
            checks.append((panel,field))
        for arm in MODES:
            p = RUN/str(fold)/arm
            fit(p,source,y,train,checks,arm,binding)
            fits[f"{fold}/{arm}"] = sha_file(p/"receipt.json")
            for step in STEPS:
                model = restore(p,step)
                for panel, v in checks:
                    estimate = predict(model,v,arm)[0]
                    records(points,panel,fold,f"{arm}_recentered",step,42,estimate.cpu())
        print(f"Fold {fold}: two matched recentered fits complete.",flush=True)
    raw = with_columns(pd.DataFrame(points))
    anchor_parity(raw,known,BASE,BASE)
    raw.to_csv(RUN/"physical_leads.csv.gz",index=False,compression=GZIP)
    union = pd.concat((raw,known[known.arm.isin(MODES)]),ignore_index=True)
    comparisons = [(f"{a}_recentered",p) for a in MODES for p in (BASE,a)]
    comparisons.append((f"{MODES[0]}_recentered",f"{MODES[1]}_recentered"))
    scores = fit_scores(union,comparisons,STEPS)
    scores.to_csv(RUN/"paired.csv",index=False)
    save_receipt(RUN,"receipt.json",binding=binding,fits=fits,updates=len(fits)*STEPS[-1],
                 new_native_denoises=0,new_confirmation_opened=0)
    print(scores.query('view=="full" and rate==0 and checkpoint==240 and metric in ["mse","first","dynamic"]')[
          ["scope","arm","reference","metric","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
