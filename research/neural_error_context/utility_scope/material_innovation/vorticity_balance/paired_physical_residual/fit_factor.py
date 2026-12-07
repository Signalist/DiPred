"""Fit shared physical-clock and flexible Native states against one frozen point."""
import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from episode_model import UNIT
from factor_state import ARMS, SharedState, combine, state_input
from fit_episode import FITS, assemble, observed_validation, strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_patch import clocks
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from paired_windows import common_values, paired_indices
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
CHECKPOINTS = (240,480)


def pack(p, ids, archive, anchor, proxy):
    past, rate = clocks(p,ids)
    return state_input(past,rate,assemble(p,ids,archive,anchor,proxy,None))


@torch.inference_mode()
def predict(net, data, arm):
    pieces = [net(*data.view(i,arm))[:3] for i in torch.arange(len(data)).split(8)]
    return tuple(torch.cat([p[j].cpu() for p in pieces]) for j in range(3))


def parity(model, panel, u, arm, out):
    rows = panel.data["rows"]
    v, w = common_values(model, rows)
    gap = (v-w).square().mean((1,2,3,4)).sqrt()
    if arm!="flexible_signed":
        assert gap.max()<1e-7,gap.max().item()
    idx,_ = paired_indices(rows)
    for row,rms in zip(rows.iloc[idx][["file","group","boundary"]].to_dict("records"),gap.tolist()):
        out.append(dict(**row,scope=panel.scope,arm=arm,rms_m_s=rms))


def fit(path, source, y, order, held, name, seed, information, smoke=False):
    if not smoke and (path/"receipt.json").exists():
        assert verify(path)["definition"] == information
        assert read_json(path/"order.json")==order
        return
    torch.manual_seed(seed)
    net = SharedState().cuda()
    optimizer = torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.001)
    t0 = perf_counter()
    losses,valid = [],[]
    for k,ix in enumerate(order,1):
        d,common,individual,z = net(*source.view(ix,name))
        point = source.anchor[ix]+d
        r = (point-y[ix]).square()
        optimizer.zero_grad(set_to_none=True)
        (r.mean()/UNIT**2).backward()
        g = nn.utils.clip_grad_norm_(net.parameters(),.8)
        g_common = net.local[0].weight.grad.norm()
        g_direct = net.direct.current[0].weight.grad.norm()
        if k==1:
            assert torch.equal(point,source.anchor[ix])
            assert net.shared[-1].weight.grad.norm()>0 and net.direct.decoder[-1].weight.grad.norm()>0
        if k==2:
            assert g_common>0 and g_direct>0 and net.evaluate_time.weight.grad.norm()>0
        optimizer.step()
        vals = (r.mean(),r[:,:,:1].mean(),r[:,:,:5].mean(),r[:,:,-5:].mean(),d.square().mean(),
                common.square().mean(),individual.square().mean(),z.var(),g,g_common,g_direct)
        losses.append([k,*torch.stack(vals).detach().cpu().tolist()])
        if k in CHECKPOINTS:
            torch.save(net.state_dict(),path/f"step{k}.pt")
        if k in (120,*CHECKPOINTS):
            for p,inputs in held:
                estimate,_,_ = predict(net,inputs,name)
                r = (inputs.anchor.cpu()+estimate-p.data["y"].cpu()).square().mean((1,3,4))
                file_scores=pd.DataFrame(r.numpy()).groupby(p.data["rows"].file.to_numpy()).mean().mean()
                valid.append([k,p.scope,file_scores.mean(),file_scores.iloc[0],file_scores.iloc[:5].mean(),file_scores.iloc[-5:].mean()])
    if smoke:
        return
    pnames = ["step","mse","first","early5","late5","energy","shared_energy","individual_energy","state_variance",
              "overall_gradient","shared_gradient","individual_gradient"]
    trace = pd.DataFrame(losses,columns=pnames)
    assert trace.notna().all().all()
    trace.to_csv(path/"train.csv",index=False)
    pd.DataFrame(valid,columns=["step","scope","mse","first","early5","late5"]).to_csv(path/"validation.csv",index=False)
    write(path/"order.json",order)
    save_receipt(path,"receipt.json",definition=information,updates=len(order),seconds=perf_counter()-t0,
                 parameters=sum(p.numel() for p in net.parameters()),new_native_denoises=0,new_confirmation_opened=0)


def load_factor(where,step):
    p = where/f"step{step}.pt"
    assert sha_file(p)==read_json(where/"receipt.json")["products"][p.name]
    net = SharedState().cuda().eval()
    net.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
    return net


def decompose(rows, p, e, a, b, arm, fold, seed, step):
    energies = tuple(z.mean((1,3,4)) for z in
                     (e.square(),2*e*a,2*e*b,a.square(),b.square(),2*a*b,(e-a-b).square()))
    plain, sa,sb, pa,pb, coupled, result = energies
    torch.testing.assert_close(plain-sa-sb+pa+pb+coupled,result,atol=1e-8,rtol=1e-5)
    keys = ["anchor_mse","alignment_shared","alignment_individual","shared_energy","individual_energy",
            "cross_energy","final_mse"]
    meta = p.data["rows"][["file","rate","boundary","group"]].to_dict("records")
    cells = torch.stack(energies,dim=-1).tolist()
    for info,leads in zip(meta,cells):
        for i,lit in enumerate(leads,1):
            rows.append(dict(**info,scope=p.scope,arm=arm,fold=fold,seed=seed,checkpoint=step,lead=i,**dict(zip(keys,lit))))


def run(role,seed,smoke):
    torch.backends.cuda.matmul.allow_tf32=False
    bank,archive = MatchedWindows(), HiddenArchive()
    original = FITS/f"{role}_prefix_{seed}_480"
    verify(original)
    folder = ROOT/"factor"/f"{role}_{seed}"
    note = folder/"definition.json"
    identity = dict(code={f:sha_file(ROOT/f) for f in ("fit_factor.py","factor_state.py","FACTOR.md")},
                    source=bank.provenance, native=sha_file(RECORD/"receipt.json"), seed=seed,role=role,
                    arms=list(ARMS),order=sha_file(original/"receipt.json"))
    if not smoke:
        folder.mkdir(exist_ok=True,parents=True)
        if not note.exists():
            write(note,identity)
        assert read_json(note)==identity
    output,utility,short,audit,alignment,proof = [],[],[],[],[],{}
    for f,_ in enumerate(FOLDS):
        a,b,panels,matches,_,cutoff,*_ = bank.fold(f)
        n = len(a.data["rows"])
        ids = matched_ids(matches,n)
        selected = [(a,ids["measured"]),(b,[j-n for j in ids["numerical"]])]
        selected = selected if role=="mixed" else selected[:1]
        anchor,proxy = strategy(role,f,seed,cutoff)
        source = [pack(p,idx,archive,anchor,proxy) for p,idx in selected]
        for (p,idx),u in zip(selected,source):
            fast,slow=paired_indices(p.data["rows"].iloc[idx])
            assert torch.equal(u.history[fast],u.history[slow])
            torch.testing.assert_close(u.forecast.outcomes[fast],u.forecast.outcomes[slow],atol=4e-6,rtol=1e-6)
            assert torch.equal(u.ticks[fast,1::2],u.ticks[slow,:10])
        data = combine(*source) if len(source)==2 else source[0]
        y = torch.cat([p.data["y"][idx] for p,idx in selected])
        order = read_json(original/str(f)/"direct_moment"/"order.json")
        if smoke:
            for arm in ARMS:
                fit(folder,data,y,order[:4],[],arm,seed,None,True)
            print("verified common past, exact common timestamps and both active pathways",flush=True)
            return
        history = {t for p,idx in selected for t in tensor_keys(p.data["x"][idx])}
        held = []
        for p in panels:
            assert history.isdisjoint(tensor_keys(p.data["x"]))
            u = pack(p,slice(None),archive,anchor,proxy)
            held.append((p,u))
            records(output,p,f,"factor_anchor",0,seed,u.anchor.cpu())
        for arm in ARMS:
            where = folder/str(f)/arm
            where.mkdir(exist_ok=True,parents=True)
            fit(where,data,y,order,held,arm,seed,sha_file(note))
            proof[f"{f}/{arm}"] = sha_file(where/"receipt.json")
            for step in CHECKPOINTS:
                net = load_factor(where,step)
                for p,u in held:
                    d,shared,local = predict(net,u,arm)
                    point = u.anchor.cpu()+d
                    records(output,p,f,arm,step,seed,point)
                    signed_rows(utility,p,arm,role,f,seed,step,point,d)
                    if step==480:
                        parity(shared,p,u,arm,audit)
                        decompose(alignment,p,p.data["y"].cpu()-u.anchor.cpu(),shared,local,arm,f,seed,step)
                        rows = p.data["rows"][["file","group","rate","boundary"]].to_dict("records")
                        short.extend(observed_validation(net.direct,u.forecast,rows,p.scope,f,seed,arm))
            print("canonical versus view-dependent state",role,seed,f,arm,flush=True)
    df = with_columns(pd.DataFrame(output))
    key = ["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not df.duplicated(key+["lead"]).any() and df.groupby(key).lead.nunique().eq(20).all()
    df.to_csv(folder/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(folder/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(short).to_csv(folder/"observed_leaveout.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(audit).to_csv(folder/"physical_time_parity.csv",index=False)
    pd.DataFrame(alignment).to_csv(folder/"branch_utility.csv.gz",index=False,compression=GZIP)
    save_receipt(folder,"receipt.json",definition=sha_file(note),fits=proof,updates=len(proof)*CHECKPOINTS[-1],
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role",choices=("mixed","measured"),default="mixed")
    parser.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    parser.add_argument("--smoke",action="store_true")
    cmd=parser.parse_args()
    configure()
    run(cmd.role,cmd.seed,cmd.smoke)
