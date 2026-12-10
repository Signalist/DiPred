"""Fit the parity response with an identical frozen point for every arm."""

from context_data import MOTION, ROOT, load_groups

from time import perf_counter

import numpy as np
import pandas as pd
import torch

from fit_crossfit import STRICT, thaw
from fit_parity import ARMS, EVEN, REFERENCES, parity_pack
from fit_phase import GZIP, output_rows, save
from history_basis import native_defaults
from kinematics_data import device, digest
from phase_corrector import PhaseHead, predict
from phase_regime_data import order
from score_context import physical

SEED = 42
STEP = 240
OUT = ROOT/"frozen_motion"


def response(model,pack,index,arm):
    context = "displaced" if arm=="odd_displaced" else "aligned"
    p,m = (model(pack,index,f"{context}_{sign}") for sign in ("positive","negative"))
    select = 1 if arm==EVEN else -1
    direction = (p[1]+select*m[1])*.5
    state = (p[2]+select*m[2])*.5
    return direction,state


def fit(pack,base,truth,scales,draw,arm,folder):
    folder.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    model = PhaseHead(pack.shared.shape[1]).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.001)
    logs = []
    start = perf_counter()
    for step,indices in enumerate(draw,1):
        i = torch.as_tensor(indices,device=truth.device)
        d,z = response(model,pack,i,arm)
        p = base[i]+d
        l = (p-truth[i]).square().mean((1,3,4))
        loss = (l.mean(1)/scales[i]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),.8)
        head = model.dynamic_head.weight.grad.norm()
        memory = model.values.weight.grad.norm()
        if step==1:
            assert torch.equal(p,base[i]) and head>0
        if step==2:
            assert memory>0
        opt.step()
        align = (2*d*(truth[i]-base[i])).mean()
        values = (loss,l.mean(),l[:,0].mean(),l[:,:5].mean(),l[:,-5:].mean(),d.square().mean(),align,
                  z.var(unbiased=False),norm,head,memory)
        logs.append([step,perf_counter()-start,*torch.stack(values).detach().cpu().tolist()])
    labels = ("step","seconds","objective","mse","first","first5","last5","response_energy",
              "twice_alignment","state_variance","gradient","head_grad","memory_grad")
    trace = pd.DataFrame(logs,columns=labels)
    assert np.isfinite(trace.to_numpy()).all()
    trace.to_csv(folder/"train.csv",index=False)
    torch.save(model.state_dict(),folder/"response.pt")
    save(folder,arm=arm,step=STEP,fitted_parameters=sum(p.numel() for p in model.parameters()),
         train_presentations=draw.size,new_native_denoises=0)
    return model.eval()


@torch.inference_mode()
def issue(model,pack,base,arm):
    ix = torch.arange(len(base),device=pack.anchor.device)
    delta = torch.cat([response(model,pack,part,arm)[0].cpu() for part in ix.split(8)])
    return base+delta


def run():
    OUT.mkdir(exist_ok=True)
    (src,fields),held,fixed,identity = load_groups(with_shear=True)
    anchor = fixed["anchor"]
    train = parity_pack(src,{k:v for k,v in fields.items() if k!="y"},anchor)
    frozen_dir = STRICT/str(SEED)/"trained"
    motion = thaw(frozen_dir,train)
    base = predict(motion,train,MOTION)
    draw = order(src,STEP,SEED)
    pd.DataFrame(draw).stack().reset_index(name="source_index").to_csv(OUT/"draws.csv.gz",index=False,compression=GZIP)
    truth = fields["y"].cuda()
    scales = truth.new_tensor([fixed["fixed_risk"][d] for d in src.domain])
    fitted = {}
    for arm in ARMS:
        fitted[arm] = fit(train,base,truth,scales,draw,arm,OUT/arm)
        print(f"{arm}: {STEP} frozen-receiver updates",flush=True)
    results = []
    for rows,fields in held:
        p = parity_pack(rows,{k:v for k,v in fields.items() if k!="y"},anchor)
        b = predict(motion,p,MOTION).cpu()
        forecasts = {k:fields[k] for k in REFERENCES}
        forecasts.update(frozen_point=fields[anchor],frozen_motion=b)
        for arm,forecast in forecasts.items():
            output_rows(results,rows,arm,0,SEED,forecast,fields["y"],b)
        for arm,net in fitted.items():
            output_rows(results,rows,arm,STEP,SEED,issue(net,p,b,arm),fields["y"],b)
    pd.DataFrame(results).to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    codes = ("freeze_motion.py","FROZEN_MOTION.md","fit_parity.py","score_context.py","context_data.py")
    save(OUT,code={f:digest(ROOT/f) for f in codes},data=identity,motion=digest(frozen_dir/"receipt.json"),
         arm_hashes={a:digest(OUT/a/"receipt.json") for a in ARMS},new_native_denoises=0,
         new_confirmation_opened=0)
    scores = OUT/"scores"
    scores.mkdir(exist_ok=True)
    physical(OUT,scores,"fixed_motion",("odd_aligned",),(*REFERENCES,"odd_displaced","even_aligned",
             "frozen_point","frozen_motion"),(STEP,))
    save(scores,fit=digest(OUT/"receipt.json"),new_confirmation_opened=0)


if __name__=="__main__":
    device()
    native_defaults()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
