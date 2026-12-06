"""Fit matched signed innovation heads on a byte-pinned frozen trajectory archive."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from cf_archive import HERE as CALIBRATION, SEEDS, read_cache
from cylinder_data import BASE, HISTORY, ID
from fit_confidence import clock_apply, tag
from fit_cylinder_state import schedule, verify_clock
from fit_material import set_device
from innovation_fields import ARMS, InnovationReadout, current_fields, frame_norm, message_fields
from kinematics_data import digest
from physical_metrics import rows
from sequence_model import differences, low

HERE = Path(__file__).resolve().parent
RUNS = HERE/"runs"
FROZEN = "frozen_calibrated"
STEPS = (240,480,600)
KEYS = (*ID,"group","dt")
REFS = ("native","simple_refit","prior_final","strong_state_history","empirical","fforma6",
        "ordinary_logit",BASE,HISTORY)
CAL_SCORES = CALIBRATION/"results/physical_leads.csv.gz"
FREEZE = CALIBRATION/"transfer_freeze.json"


def read_json(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data,indent=2,sort_keys=True)+"\n")


def offset_for(meta, device):
    labels = ["{}:{}".format(a.file,a.boundary) for a in meta.itertuples(index=False)]
    offsets = [9+hashlib.sha256(s.encode()).digest()[0]%3 for s in labels]
    return torch.tensor(offsets,dtype=torch.long,device=device)


def frozen_point(bank, index, cache, seed, out_of_fold):
    stamp = read_json(FREEZE)
    weights = {int(r):g for r,g in stamp["candidates"][str(seed)]["fit_clock"].items()}
    delta = cache[tag("support",seed,out_of_fold)]
    return clock_apply(weights,index,bank[BASE],delta)[0]


def clock_rates(meta, x):
    values = x.new_tensor(meta.rate.to_numpy())
    assert set(meta.rate)=={1,2} or meta.rate.isin((1,2)).all()
    return values


class InputBank:
    def __init__(self, bank, center, index):
        # Truth is absent from the signature of every feature constructor.
        self.center = center
        self.rates = clock_rates(index, bank["x"])
        self.current = current_fields(bank["x"],center,bank["native"],bank["history_endpoint"],self.rates)
        self.messages = {}
        self.mask = None
        offset = offset_for(index, center.device)
        for arm in ARMS:
            f,mask = message_fields(bank["native"],center,bank["history_endpoint"],bank[HISTORY],
                                    self.rates,offset,arm)
            if self.mask is None:
                self.mask = mask
            assert torch.equal(mask,self.mask)
            self.messages[arm] = f
        target = frame_norm(self.messages["aligned"])
        self.norm_error = {}
        for arm,msg in self.messages.items():
            a = frame_norm(msg)
            live = a.gt(1e-7)&target.gt(1e-7)
            error = ((a-target).abs()/target.clamp_min(1e-7))[live].max().item() if live.any() else 0.
            assert error < 2e-5
            self.norm_error[arm] = dict(max_relative=error,nonzero_target_zero_input=int((a.le(1e-7)&target.gt(1e-7)).sum()))
            assert torch.equal(msg[:,:,2],self.messages["aligned"][:,:,2])

    def input(self, arm, ids):
        return self.current[ids],self.messages[arm][ids],self.mask[ids],self.rates[ids]


@torch.no_grad()
def prior_check(panel,bank,index,center,seed):
    recorded = pd.read_csv(CAL_SCORES,usecols=[*ID,"lead","mse","seed","arm","checkpoint"])
    ref = recorded[recorded.panel.eq(panel)&recorded.arm.eq("fit_clock")&recorded.seed.eq(seed)
                   &recorded.checkpoint.eq(480)]
    basis = index[list(ID)]
    score = (bank["y"]-center).square().mean((1,3,4)).cpu().numpy()
    frame = pd.concat((basis,pd.DataFrame(score,columns=range(1,21))),axis=1)
    p = frame.melt(id_vars=list(ID),var_name="lead",value_name="actual")
    joined = p.merge(ref[[*ID,"lead","mse"]],on=[*ID,"lead"],validate="one_to_one")
    assert len(joined)==len(p)
    d = (joined.actual-joined.mse).abs().max()
    assert d<5e-8,d
    return float(d)


def dev_panels(seed, in_fit):
    result = []
    for panel,bank,idx,cache in read_cache():
        verify_clock(idx,bank)
        oof = panel=="fit" and not in_fit
        center = frozen_point(bank,idx,cache,seed,oof)
        features = InputBank({k:bank[k] for k in ("x","native","history_endpoint",HISTORY)},center,idx)
        check = None if panel=="fit" else prior_check(panel,bank,idx,center,seed)
        result.append(dict(panel=panel,index=idx, truth=bank["y"], inputs=features,
                           refs={k:bank[k] for k in REFS} if panel!="fit" else {},
                           history=bank["history_endpoint"],last=bank["x"][:,:,-1:],
                           frozen_mse_difference=check))
    all_files = [set(p["index"].file) for p in result]
    assert len(set.union(*all_files))==sum(map(len,all_files))
    return result


def fit_scale(src):
    center,y,ids = src["inputs"].center,src["truth"],src["index"]
    value = (center-y).square().mean((1,2,3,4)).cpu().numpy()
    by_file = ids.assign(mse=value).groupby(["rate","file"]).mse.mean().groupby("rate").mean()
    return by_file.to_dict(), center.new_tensor(ids.rate.map(by_file).to_numpy())


def spatial_blocks(tensor):
    n,t,k,c,h,w = tensor.shape
    assert (h,w)==(16,32)
    return tensor.reshape(n,t,k,c,4,4,4,8).permute(0,1,4,6,2,3,5,7).reshape(n,t,16,k,-1)


@torch.no_grad()
def span_diagnostic(part):
    """Target-informed least squares in 16 signed space-time patch bases."""
    context,index,y = part["inputs"],part["index"],part["truth"]
    center = context.center
    residual = low(y-center).transpose(1,2)
    target = spatial_blocks(residual.unsqueeze(2)).double().transpose(-1,-2)
    native_mse = (y-center).square().mean((1,3,4)).cpu().numpy()
    h = low(part["history"]-center).transpose(1,2)
    motion = differences(low(center),low(part["last"])).transpose(1,2)
    extra = torch.stack((h,motion),dim=2)
    output = []
    basis_names = ("current","aligned","mismatched","history")
    for arm in basis_names:
        directions = context.messages[arm]
        if arm=="current":
            directions = directions[:,:,2:3]
        blocks = spatial_blocks(torch.cat((directions,extra),dim=2)).double()
        q = torch.nn.functional.normalize(blocks, dim=-1,eps=1e-10)
        gram = q @ q.transpose(-2,-1)
        rhs = q @ target
        coeff = torch.linalg.pinv(gram,hermitian=True,rtol=1e-7) @ rhs
        energy = (rhs*coeff).sum((2,3,4)).clamp_min(0).div(2*32*64).cpu().numpy()
        assert np.max(energy-native_mse)<1e-7
        pred = np.maximum(0,native_mse-energy)
        m = index[list(KEYS)]
        for lead in range(20):
            output.append(m.assign(lead=lead+1,arm=arm,frozen_mse=native_mse[:,lead],
                                   oracle_mse=pred[:,lead],projection_energy=energy[:,lead]))
    return pd.concat(output,ignore_index=True)


@torch.inference_mode()
def infer(model, input_bank, arm):
    deltas = []
    for j in np.array_split(np.arange(len(input_bank.center)),np.arange(8,len(input_bank.center),8)):
        d,_ = model(*input_bank.input(arm,j))
        deltas.append(d)
    return input_bank.center+torch.cat(deltas)


def stats(part, arm, pred, checkpoint):
    context = part["inputs"]
    return [dict(r,checkpoint=checkpoint) for r in rows(
        part["index"][list(KEYS)].to_dict("records"),arm,pred,part["truth"],context.center)]


def train(arm,seed,source,held,draws,norm,path):
    p = path/arm
    p.mkdir(exist_ok=True)
    claim = p/"receipt.json"
    if claim.exists():
        record = read_json(claim)
        assert all(digest(p/k)==v for k,v in record["products"].items())
        return record
    torch.manual_seed(seed)
    model = InnovationReadout().cuda()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0005)
    context,y = source["inputs"],source["truth"]
    traces,evidence,validation = [],[],[]
    start = perf_counter()
    files = {}
    for update,ids in enumerate(draws,1):
        optimizer.zero_grad(set_to_none=True)
        delta,latent = model(*context.input(arm,ids))
        pred = context.center[ids]+delta
        if update==1:
            assert torch.equal(pred,context.center[ids])
        mse = (pred-y[ids]).square().mean((1,3,4))
        loss = (mse.mean(1)/norm[ids]).mean()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        gq = model.current[0].weight.grad.norm()
        gv = model.messages[0].weight.grad.norm()
        gs = model.score.weight.grad.norm()
        if update==4:
            assert min(gq.item(),gv.item(),gs.item())>0,(arm,gq,gv,gs)
        optimizer.step()
        d = delta.detach()
        line=torch.stack((loss,mse.mean(),mse[:,0].mean(),mse[:,:5].mean(),mse[:,-5:].mean(),
                          d.square().mean(),latent.detach().var(),grad,gq,gv,gs)).detach().cpu().tolist()
        assert np.isfinite(line).all()
        traces.append((update,*line))
        if update in STEPS:
            model.eval()
            for part in held:
                value = infer(model,part["inputs"],arm)
                actual = stats(part,arm,value,update)
                evidence.extend(actual)
                r = pd.DataFrame(actual).groupby(["rate","file"]).mse.mean().groupby("rate").mean()
                validation.extend(dict(panel=part["panel"],rate=int(k),update=update,mse=float(v)) for k,v in r.items())
            name = f"step{update}.pt"
            torch.save(model.state_dict(),p/name)
            files[name]=digest(p/name)
            model.train()
            print(arm,seed,update,"training MSE",round(line[1],8),"seconds",round(perf_counter()-start,1),flush=True)
    columns = ("update","loss","mse","first","early5","late5","delta_energy","latent_var","gradient",
               "current_gradient","message_gradient","score_gradient")
    pd.DataFrame(traces,columns=columns).to_csv(p/"train.csv",index=False)
    pd.DataFrame(validation).to_csv(p/"validation.csv",index=False)
    pd.DataFrame(evidence).to_csv(p/"physical_leads.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    files.update({k:digest(p/k) for k in ("train.csv","validation.csv","physical_leads.csv.gz")})
    record = dict(arm=arm,seed=seed,parameters=sum(w.numel() for w in model.parameters()),steps=len(draws),
                  step4_gradients=dict(zip(columns[-3:],traces[3][-3:])),zero_increment_at_initialization=True,
                  physical_leads=len(evidence),products=files)
    write(claim,record)
    return record


def finish(root, parts, seed, in_fit):
    seq = []
    for part in parts[1:]:
        context = part["inputs"]
        for k,v in dict(part["refs"],**{FROZEN:context.center}).items():
            seq.extend(stats(part,k,v,0))
    pd.DataFrame(seq).to_csv(root/"references.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    spans = pd.concat([span_diagnostic(p) for p in parts[1:]],ignore_index=True)
    spans.to_csv(root/"oracle_leads.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    products = {k:digest(root/k) for k in ("references.csv.gz","oracle_leads.csv.gz")}
    write(root/"receipt.json",dict(lock=digest(root/"lock.json"),products=products,
          arms={a:digest(root/a/"receipt.json") for a in ARMS},seed=seed,fit_base="in_fit" if in_fit else "reynolds_out_of_fold",
          physical_reference_leads=len(seq),oracle_leads=len(spans),new_native_denoises=0,independent_confirmation_opened=0))


def main(seed, in_fit=False):
    set_device()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(seed)
    parts=dev_panels(seed,in_fit)
    source = parts[0]
    assert source["panel"]=="fit" and len(source["index"])==224
    meta = source["index"]
    draws = schedule(meta,seed,STEPS[-1])
    scales,norm = fit_scale(source)
    root = RUNS/("in_fit_"+str(seed) if in_fit else str(seed))
    root.mkdir(parents=True,exist_ok=True)
    inventory = [dict(update=k+1,row=int(i),file=meta.file.iloc[i],rate=int(meta.rate.iloc[i]))
                 for k,b in enumerate(draws) for i in b]
    pd.DataFrame(inventory).to_csv(root/"fit_draws.csv",index=False)
    config = dict(code=digest(Path(__file__)),model=digest(HERE/"innovation_fields.py"),
                  protocol=digest(HERE/"PROTOCOL.md"),seed=seed,fit_in_fold=in_fit,
                  old_motion_archive=digest(CALIBRATION/"archive_receipt.json"),frozen_methods=digest(FREEZE),
                  previous_scores=digest(CAL_SCORES),norm=scales,draws=digest(root/"fit_draws.csv"),
                  frozen_mse_difference={p["panel"]:p["frozen_mse_difference"] for p in parts},
                  message_norm_proof={p["panel"]:p["inputs"].norm_error for p in parts},
                  counts={p["panel"]:len(p["index"]) for p in parts},new_native_denoises=0,
                  independent_confirmation_opened=0)
    if (root/"lock.json").exists():
        assert read_json(root/"lock.json")==json.loads(json.dumps(config))
    else:
        write(root/"lock.json",config)
    records = {a:train(a,seed,source,parts[1:],draws,norm,root) for a in ARMS}
    assert len({k["parameters"] for k in records.values()})==1
    finish(root,parts,seed,in_fit)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    p.add_argument("--in-fit",action="store_true")
    args=p.parse_args()
    main(args.seed,args.in_fit)
