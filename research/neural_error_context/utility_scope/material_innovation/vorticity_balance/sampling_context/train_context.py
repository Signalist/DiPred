"""Train matched contextual correctors on the pinned 20-to-20 source archives."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from context_model import ARMS, CONTEXTS, ContextCorrection, future_tokens, indices, observed_tokens
from cylinder_data import BASE, HISTORY, HERE as STATE, ID, read
from fit_cylinder_state import BATCH, normalization, verify_clock
from fit_material import set_device
from kinematics_data import digest
from physical_metrics import rows
from sequence_model import synthesize

HERE = Path(__file__).resolve().parent
RESULT = HERE / "runs"
BINDING = STATE / "data_receipt.json"
VALIDATIONS = (120, 240, 360)
SAVED = (120, 360)
COLUMNS = (*ID, "group", "dt")
REFS = ("native", "simple_refit", "prior_final", "strong_state_history", "empirical",
        "fforma6", "ordinary_logit", "persistence", "past_mean", BASE, HISTORY)


def read_json(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True)+"\n")


def startup():
    set_device()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True


class Panel:
    def __init__(self, name, bank, metadata):
        verify_clock(metadata, bank)
        self.name = name
        self.truth = bank["y"]
        self.center = bank[BASE]
        self.meta = metadata.reset_index(drop=True)
        self.parts = {}
        self.refs = {k: bank[k] for k in REFS} if name != "fit" else {}
        for rate, block in self.meta.groupby("rate"):
            ids = block.index.to_numpy()
            x, center = bank["x"][ids], bank[BASE][ids]
            future = {k: future_tokens(x,center,bank[v][ids],int(rate))
                      for k,v in (("native","native"),("history","history_endpoint"))}
            observation = {m:observed_tokens(x,int(rate),m) for m in CONTEXTS[rate]}
            local = np.full(len(metadata),-1,dtype=np.int64)
            local[ids] = np.arange(len(ids))
            self.parts[int(rate)] = (ids, future, observation, local)
        for tag in ("sparse_short", "sparse_long"):
            a,b = self.parts[1][2][tag],self.parts[2][2][tag]
            assert torch.equal(a,b),(name,tag,(a-b).abs().max().item())
        self.clock_check = dict(common_history_contexts=["sparse_short","sparse_long"],
                                equal_common_history_tensor=True, equal_common_truth=True,
                                original_files=int(self.meta.file.nunique()), windows=len(self.meta))

    def batch(self, ids, rate, context, arm):
        _, future, observation, positions = self.parts[rate]
        selected = positions[ids]
        assert (selected>=0).all()
        query = "history" if arm=="history_recurrent" else "native"
        return observation[context][selected],future[query][selected]


def panels():
    data = []
    for name, bank, index in read():
        data.append(Panel(name,bank,index))
        if name=="fit":
            scales, fit_norm = normalization(bank,index)
    a,b,c = [set(d.meta.file) for d in data]
    assert not (a&b or b&c or a&c)
    return data, scales, fit_norm


def schedule(meta, seed, steps, fixed=None):
    rng = np.random.default_rng(seed)
    per_file = {rate: {name:g.index.to_numpy() for name,g in m.groupby("file",sort=True)}
                for rate,m in meta.groupby("rate")}
    assert set(per_file[1])==set(per_file[2])
    names = sorted(per_file[1])
    variants = list(itertools.product(CONTEXTS[1],CONTEXTS[2])) if fixed is None else [fixed]
    counts = []
    draws = []
    for step in range(steps):
        if step%len(variants)==0:
            order = rng.permutation(len(variants))
        masks = variants[order[step%len(variants)]]
        files = rng.choice(names,size=BATCH,replace=False)
        blocks = {}
        for rate, subset, context in ((1,files[:BATCH//2],masks[0]),(2,files[BATCH//2:],masks[1])):
            picks = np.array([rng.choice(per_file[rate][f]) for f in subset],dtype=np.int64)
            blocks[rate] = (context,picks)
            for ix in picks:
                counts.append(dict(update=step+1,rate=rate,context=context,file=meta.file.iloc[ix],position=int(ix)))
        draws.append(blocks)
    return draws,pd.DataFrame(counts)


@torch.inference_mode()
def evaluate(model, panel, arm, update):
    registry = []
    summaries = []
    for rate, (ids,_,_,_) in panel.parts.items():
        original = panel.meta.iloc[ids]
        meta = original[list(COLUMNS)].to_dict("records")
        center, truth = panel.center[ids],panel.truth[ids]
        for context in CONTEXTS[rate]:
            values = []
            for part in np.array_split(ids, np.arange(8,len(ids),8)):
                obs, query = panel.batch(part, rate, context, arm)
                correction,_ = model(obs,query,arm)
                values.append(synthesize(correction))
            estimate = center+torch.cat(values)
            mse = (estimate-truth).square().mean((1,3,4))
            bins = original[["file"]].copy()
            bins = bins.assign(mse=mse.mean(1).cpu().numpy(), first=mse[:,0].cpu().numpy(),
                               early5=mse[:,:5].mean(1).cpu().numpy(),late5=mse[:,-5:].mean(1).cpu().numpy())
            s = bins.groupby("file").mean().mean().to_dict()
            summaries.append(dict(panel=panel.name,update=update,rate=rate,context=context,arm=arm,**s))
            if update in SAVED:
                registry.extend(dict(r,context=context,checkpoint=update)
                                for r in rows(meta,arm,estimate,truth,center))
    return registry,summaries


def trace_row(numbers):
    loss,mse,energy,var,grad,observed,state,initial = numbers
    return torch.stack((loss,mse.mean(),mse[:,0].mean(),mse[:,:5].mean(),mse[:,-5:].mean(),
                        energy,var,grad,observed,state,initial)).detach().cpu().tolist()


def train(arm, seed, draws, scale, source, held, root):
    folder = root / arm
    folder.mkdir(exist_ok=True)
    result = folder/"receipt.json"
    if result.exists():
        record = read_json(result)
        assert record["code_sha256"]==digest(Path(__file__))
        if all(digest(folder/p)==h for p,h in record["artifacts"].items()):
            return record
        raise ValueError(f"checkpoint artifact identity changed for {arm}")
    torch.manual_seed(seed)
    model = ContextCorrection().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0005)
    start = perf_counter()
    trace, validation, scored = [],[],[]
    weights = {}
    for update,blocks in enumerate(draws,1):
        opt.zero_grad(set_to_none=True)
        loss, actual, energy, variance = [],[],[],[]
        for rate,(context,ids) in blocks.items():
            obs,query = source.batch(ids,rate,context,arm)
            increment,state = model(obs,query,arm)
            d = synthesize(increment)
            center = source.center[ids]
            prediction = center+d
            if update==1:
                assert torch.equal(prediction,center)
            mse = (prediction-source.truth[ids]).square().mean((1,3,4))
            loss.append((mse.mean(1)/scale[ids]).mean())
            actual.append(mse.detach())
            energy.append(d.detach().square().mean())
            variance.append(state.detach().var(dim=2).mean())
        objective = torch.stack(loss).mean()
        objective.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        grad_observed = model.history.field.weight.grad.norm()
        grad_state = model.recurrent.weight.grad.norm()
        grad_initial = model.initial.weight.grad.norm()
        if update==4:
            assert min(grad_observed.item(),grad_state.item(),grad_initial.item())>0
        opt.step()
        metrics = trace_row((objective,torch.cat(actual),torch.stack(energy).mean(),torch.stack(variance).mean(),
                             grad,grad_observed,grad_state,grad_initial))
        assert np.isfinite(metrics).all()
        trace.append((update,*metrics))
        if update in VALIDATIONS:
            model.eval()
            for panel in held:
                p,s = evaluate(model,panel,arm,update)
                scored.extend(p)
                validation.extend(s)
            if update in SAVED:
                name = f"step{update}.pt"
                torch.save(model.state_dict(),folder/name)
                weights[str(update)] = digest(folder/name)
            model.train()
            print(arm,"seed",seed,"update",update,"training MSE",round(metrics[1],8),
                  "elapsed",round(perf_counter()-start,1),"s",flush=True)
    table = pd.DataFrame(trace,columns=("update","loss","mse","first","early5","late5",
                                      "update_energy","state_variance","gradient","observed_gradient",
                                      "state_gradient","initial_gradient"))
    p = pd.DataFrame(scored)
    assert p.groupby([*ID,"arm","context","checkpoint"]).lead.nunique().eq(20).all()
    table.to_csv(folder/"training.csv",index=False)
    pd.DataFrame(validation).to_csv(folder/"validation.csv",index=False)
    p.to_csv(folder/"physical_leads.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    artifacts = {k:digest(folder/k) for k in ("training.csv","validation.csv","physical_leads.csv.gz")}
    artifacts.update({f"step{step}.pt":h for step,h in weights.items()})
    report = dict(weights=weights,artifacts=artifacts,seed=seed,training_steps=len(draws),
                  code_sha256=digest(Path(__file__)),parameters=sum(v.numel() for v in model.parameters()),
                  first_delta_zero=True,step4_gradients=table.iloc[3,-3:].to_dict(),
                  elapsed_seconds=perf_counter()-start,physical_leads=len(p))
    write(result,report)
    return report


def references(held, root):
    lines = []
    for panel in held:
        points = panel.meta[list(COLUMNS)].to_dict("records")
        for arm,y in panel.refs.items():
            lines.extend(rows(points,arm,y,panel.truth,panel.center))
    pd.DataFrame(lines).to_csv(root/"references.csv.gz",index=False,compression={"method":"gzip","mtime":0})


def main(seed, fixed):
    root = RESULT / (str(seed) if fixed is None else f"fixed_{fixed[0]}_{fixed[1]}_{seed}")
    root.mkdir(exist_ok=True,parents=True)
    startup()
    data,scales,norm = panels()
    draws, ledger = schedule(data[0].meta,seed,VALIDATIONS[-1],fixed)
    ledger.to_csv(root/"fit_draws.csv",index=False)
    binding = dict(code=digest(Path(__file__)),model=digest(HERE/"context_model.py"),protocol=digest(HERE/"PROTOCOL.md"),
                   source_archive=digest(BINDING),parent_cylinder_panels=read_json(BINDING)["roles"],
                   fixed_contexts=fixed,seed=seed,training_rate_scales=scales,
                   draws=digest(root/"fit_draws.csv"),new_native_denoises=0,confirmation_files_opened=0,
                   contexts={str(r):{k:list(indices(r,k)) for k in v} for r,v in CONTEXTS.items()},
                   panels={p.name:p.clock_check for p in data})
    lock = json.loads(json.dumps(binding))
    if (root/"lock.json").exists():
        assert read_json(root/"lock.json")==lock
    else:
        write(root/"lock.json",binding)
    print("Verified exact shared physical observation sequences and target times on all panels",flush=True)
    stamp = {arm:train(arm,seed,draws,norm,data[0],data[1:],root) for arm in ARMS}
    assert len({q["parameters"] for q in stamp.values()})==1
    references(data[1:],root)
    write(root/"receipt.json",dict(arms=stamp,frozen=digest(root/"lock.json"),references=digest(root/"references.csv.gz"),
                                 new_native_denoises=0,confirmation_files_opened=0))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--fixed",nargs=2,metavar=("FINE","COARSE"))
    a=p.parse_args()
    if a.fixed and any(context not in CONTEXTS[rate] for rate,context in enumerate(a.fixed,1)):
        p.error("each fixed context must exist for its assigned cadence")
    main(a.seed,None if a.fixed is None else tuple(a.fixed))
