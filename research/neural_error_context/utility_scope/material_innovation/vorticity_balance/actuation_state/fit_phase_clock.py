"""Train matched frozen-anchor readouts with estimated, fixed, and diagnostic phase clocks."""

import argparse
from dataclasses import dataclass
from math import pi,sqrt
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire_poitiers import sha_file,write
from audit_free_increments import diagnostics
from data_band import MatchedWindows
from density_model import predict,prepare
from episode_model import UNIT
from fit_broad_coverage import ANCHOR_LABEL,load_supervision
from fit_dictionary import BASIS,COVERAGE,EXPERTS,batches
from fit_dynamics import measure
from fit_horizon_state import save_receipt,verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX,auxiliary
from hidden_cache import HiddenArchive
from intersection import defect,field,orthogonal,patches
from issue_direction_panel import KEYS,TAG
from pair_model import PairCorrection
from prepare_broad_context import OUT as CONTEXT,load_context
from probe_actuation import OUT as PROBE,ROOT
from residual_coordinates import previous_clock
from ridge_data import FOLDS
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from train_prefix import configure

ARMS = ("ordered","activity","shuffled","constant","nominal")
STEPS = (240,480)
OUT = ROOT/"phase_fits"


@dataclass
class PhaseInputs:
    base: object
    frequencies: dict

    @property
    def anchor(self):
        return self.base.anchor

    def __len__(self):
        return len(self.base)


class PhaseClock(PairCorrection):
    def __init__(self):
        super().__init__()
        self.phase = nn.Conv3d(12,2,1)

    def forward(self,inputs,indices,mode):
        base = inputs.base
        pack = base.pair
        fine = pack.item.base.fine
        q,s,rates,v,_ = fine.reading(indices,0,"pooled_free")
        q,s = self.query(q),self.past(s)
        past = s.unsqueeze(2).expand(-1,-1,q.shape[2],-1,-1)
        h = self.join(torch.cat((q,previous_clock(q,rates),past),dim=1))
        p = pack.anchor[indices]
        action = F.avg_pool3d(p-v,(1,2,2))
        h = torch.cat((h,(action/UNIT).asinh()),dim=1)
        query = self.lookup(F.avg_pool3d(h,(1,2,2)))
        known = pack.keys[indices]
        even,odd = pack.even[indices],pack.odd[indices]
        compact = (torch.cat((even,odd),dim=1)/UNIT).asinh()
        base_score = torch.einsum("ncthw,nckhw->ntkhw",query,self.key(known))/sqrt(query.shape[1])
        lead = .02*rates.reshape(-1,1)*torch.arange(1,q.shape[2]+1,device=q.device,dtype=q.dtype)
        observed = .22*known[:,6,:,0,0]
        frequency = inputs.frequencies[mode][indices].reshape(-1,1,1)
        angle = 2*pi*frequency*(lead[:,:,None]-observed[:,None,:])
        phase = torch.stack((angle.cos(),angle.sin()),dim=1)
        bias = torch.einsum("ncthw,nctk->ntkhw",self.phase(query),phase)/sqrt(2)
        values = self.value(torch.cat((known,compact),dim=1))
        state = torch.einsum("ntkhw,nckhw->ncthw",(base_score+bias).softmax(dim=2),values)
        high = F.interpolate(state,size=h.shape[2:],mode="trilinear",align_corners=False)
        raw = self.decode(torch.cat((h,high),dim=1))
        raw = UNIT*F.interpolate(raw,size=p.shape[2:],mode="trilinear",align_corners=False)
        delta = field(orthogonal(patches(raw).double(),base.axes[indices]),raw)
        return p+delta,delta,state


def align(base,predictions,roster,fold,part):
    table = predictions[(predictions.fold==fold)&(predictions.part==part)]
    key = pd.MultiIndex.from_frame(roster[KEYS])
    choices = {}
    for arm in ARMS:
        if arm=="nominal":
            values = table[table.arm.eq("mean")].set_index(KEYS).loc[key,"forcing_hz"].to_numpy()
        else:
            mode = "mean" if arm=="constant" else arm
            values = table[table.arm.eq(mode)].set_index(KEYS).loc[key,"predicted_hz"].to_numpy()
        choices[arm] = base.anchor.new_tensor(values)
    assert all(len(x)==len(base) for x in choices.values())
    return PhaseInputs(base,choices)


def source_order(rows,seed):
    rng = np.random.default_rng(seed)
    pool = []
    for _,original in rows.groupby("file"):
        balances = [x.sort_values("rate").index.tolist() for _,x in original.groupby("boundary")]
        assert all(rows.iloc[ids].rate.to_list()==[1,2] for ids in balances)
        pool.append(balances)
    return np.array([[j for i in rng.choice(len(pool),4,replace=False)
                      for j in pool[i][rng.integers(len(pool[i]))]] for _ in range(STEPS[-1])])


def train(path,data,truth,draws,held,arm,seed,definition):
    if path and (path/"receipt.json").is_file():
        assert verify(path)["definition"]==definition
        return
    if path:
        path.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    model = PhaseClock().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    raw,probes = [],[]
    start = perf_counter()
    for step,batch in enumerate(draws,1):
        ids = torch.as_tensor(batch,device=truth.device)
        point,delta,state = model(data,ids,arm)
        error = (point-truth[ids]).square()
        opt.zero_grad(set_to_none=True)
        (error.mean()/UNIT**2).backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(),.8)
        head,phase,query = (layer.weight.grad.norm() for layer in (model.decode[-1],model.phase,model.query[0]))
        if step==1:
            assert torch.equal(point,data.anchor[ids]) and head>0
        if step==2:
            assert phase>0 and query>0
        opt.step()
        stats = (error.mean(),error[:,:,0].mean(),error[:,:,:5].mean(),error[:,:,-5:].mean(),
                 delta.square().mean(),state.var(unbiased=False),gradient,head,phase,query)
        raw.append([step,perf_counter()-start,*torch.stack(stats).detach().cpu().tolist()])
        if path and step in STEPS:
            torch.save(model.state_dict(),path/f"step{step}.pt")
        if path and step%48==0:
            panel,inputs = held
            estimate,action = predict(model,inputs,arm)
            max_dot = defect(action,inputs.base.axes)[1]
            assert max_dot<2e-7
            probes.append([step,*measure(panel,estimate),max_dot])
    names = ("step","seconds","mse","first","early5","late5","action_energy","state_variance",
             "gradient","head_grad","phase_grad","query_grad")
    assert np.isfinite(raw).all()
    if not path:
        print(f"{arm}: zero-initialized increment and nonzero learned phase gradients",flush=True)
        return
    pd.DataFrame(raw,columns=names).to_csv(path/"train.csv",index=False)
    columns = ("step","mse","mse_2_20","first","early5","late5","orthogonal_defect")
    pd.DataFrame(probes,columns=columns).to_csv(path/"validation.csv",index=False)
    save_receipt(path,"receipt.json",definition=definition,seed=seed,arm=arm,updates=len(draws),
                 examples=draws.size,parameters=sum(p.numel() for p in model.parameters()))


def restore(path,step):
    name = f"step{step}.pt"
    assert sha_file(path/name)==read_json(path/"receipt.json")["products"][name]
    model = PhaseClock().cuda().eval()
    model.load_state_dict(torch.load(path/name,map_location="cpu",weights_only=True))
    return model


def run(smoke,seed):
    truth = load_supervision()
    predictions = checked(PROBE,"predictions.csv")
    roster = checked(CONTEXT,"source_roster.csv")
    bank,cache = MatchedWindows(),HiddenArchive()
    cov,basis,experts,aux = map(verify,(COVERAGE,BASIS,EXPERTS,AUX))
    work = OUT/str(seed)
    spec = work/"definition.json"
    setup = dict(code=sha_file(__file__),protocol=sha_file(ROOT/"POINT_PROTOCOL.md"),probe=sha_file(PROBE/"receipt.json"),
                 context=sha_file(CONTEXT/"receipt.json"),center=sha_file(EXPERTS/"receipt.json"),seed=seed,
                 arms=list(ARMS),checkpoints=list(STEPS),data=bank.provenance)
    if not smoke:
        work.mkdir(exist_ok=True,parents=True)
        if not spec.is_file():
            write(spec,setup)
        assert read_json(spec)==setup
    scored,actions,ledger,products = [],[],[],{}
    for fold,groups in enumerate(FOLDS):
        rows = roster[roster.fold.eq(fold)].reset_index(drop=True)
        source,ids = load_context(fold,"cuda")
        assert ids==rows.source_row.to_list() and set(rows.group).isdisjoint(groups)
        y = truth["y"][ids].to(source.anchor)
        prepared = align(source,predictions,rows,fold,"source_inner")
        draws = source_order(rows,seed+fold)
        if smoke:
            for arm in ARMS:
                train(None,prepared,y,draws[:5],None,arm,seed,None)
            return
        _,_,_,held = batches(bank,cache,fold,cov,basis,experts)
        panel,item,p = next(q for q in held if q[0].scope==TAG)
        base = prepare(item,p,panel.data["x"],auxiliary(fold,aux))
        dev = align(base,predictions,panel.data["rows"],fold,"held")
        records(scored,panel,fold,ANCHOR_LABEL,0,seed,p.cpu())
        ledger.append(pd.DataFrame(dict(fold=fold,step=np.repeat(np.arange(1,481),8),slot=np.tile(np.arange(8),480),
                                        source_row=rows.source_row.iloc[draws.flatten()].to_numpy())))
        for arm in ARMS:
            name = f"{fold}/{arm}"
            path = work/name
            train(path,prepared,y,draws,(panel,dev),arm,seed,sha_file(spec))
            products[name] = sha_file(path/"receipt.json")
            for step in STEPS:
                value,action = predict(restore(path,step),dev,arm)
                records(scored,panel,fold,arm,step,seed,value.cpu())
                if step==STEPS[-1]:
                    diagnostics(actions,panel,arm,fold,panel.data["y"]-p,action)
            print(f"Fold {fold}: {arm} fit {len(draws)} steps on {len(rows)} windows",flush=True)
    with_columns(pd.DataFrame(scored)).to_csv(work/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(actions,ignore_index=True).to_csv(work/"action_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(ledger,ignore_index=True).to_csv(work/"draws.csv.gz",index=False,compression=GZIP)
    save_receipt(work,"receipt.json",definition=sha_file(spec),products_by_fit=products,
                 updates=len(products)*STEPS[-1],new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,default=42)
    cli.add_argument("--smoke",action="store_true")
    args = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run(args.smoke,args.seed)
