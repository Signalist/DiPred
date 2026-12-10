"""Fit equal-capacity utility readers for a fixed, legally issued forecast pair."""

from context_data import CASE, ROOT, SEEDS, rng_weights

import numpy as np
import pandas as pd
import torch
from torch import nn

from audit_coverage import OUT as COVERAGE, write
from fit_crossfit import OUT as CROSSFIT
from fit_phase import GZIP, save, trusted
from kinematics_data import digest

OUT = ROOT/"value"
ARMS = ("magnitude","signed_context","displaced_context")
FIXED = ("all_motion","all_signed","source_constant")
NAMES = (*FIXED,*ARMS,"offline_oracle")
STEPS = 240


def features(rows,arm):
    """Only observed histories and already-issued point forecasts enter this table."""
    common = [k for k in rows if k.startswith("common_")]
    candidates = [k[len("displaced_"):] for k in rows if k.startswith("displaced_")]
    label = "displaced_" if arm=="displaced_context" else "signed_"
    h = rows[[label+k for k in candidates]].to_numpy()
    if arm=="magnitude":
        h = np.abs(h)
    data = np.c_[rows[common].to_numpy(),h]
    assert np.isfinite(data).all()
    return torch.tensor(data,dtype=torch.float32)


class UtilityReader(nn.Module):
    def __init__(self,mean,scale,bias):
        super().__init__()
        self.register_buffer("mean",mean.detach().clone())
        self.register_buffer("scale",scale.detach().clone())
        self.register_buffer("bias",torch.as_tensor(bias,dtype=mean.dtype))
        width = len(mean)
        self.net = nn.Sequential(nn.Linear(width,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        z = ((x-self.mean)/self.scale).clamp(-12,12)
        return torch.sigmoid(self.net(z).squeeze(-1)+self.bias)


def opt_coefficient(t,q):
    return np.clip(t/(2*np.maximum(q,1e-20)),0,1)


def risk_columns(rows,w):
    g = w*rows["align"]-w*w*rows["power"]
    output = dict(coefficient=w,mse=rows.risk_motion-g,gain=g)
    for tag in ("mean","dynamic","first5","last5"):
        output[f"gain_{tag}"] = w*rows[f"align_{tag}"]-w*w*rows[f"power_{tag}"]
    return output


def fit(x,t,q,distribution,bias,seed,folder):
    folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    mean = (distribution[:,None]*x).mean(0)
    scale = (distribution[:,None]*(x-mean).square()).mean(0).sqrt().clamp_min(1e-5)
    net = UtilityReader(mean,scale,bias)
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    counts = []
    for step in range(1,STEPS+1):
        w = net(x)
        risk = (w.square()*q-w*t).mean()
        opt.zero_grad(set_to_none=True)
        risk.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(),.8)
        if step==1:
            assert torch.all(w==net.bias.sigmoid()) and float(norm)>0
        if step==2:
            assert float(net.net[0].weight.grad.norm())>0
        opt.step()
        counts.append((step,float(risk.detach()),float(norm),float(w.mean().detach()),float(w.std().detach())))
    log = pd.DataFrame(counts,columns=("step","negative_gain_scaled","gradient","coefficient_mean","coefficient_sd"))
    assert np.isfinite(log.to_numpy()).all()
    log.to_csv(folder/"train.csv",index=False)
    torch.save(net.state_dict(),folder/"reader.pt")
    save(folder,steps=STEPS,seed=seed,parameters=sum(p.numel() for p in net.parameters()))
    return net.eval()


def restore(folder):
    trusted(folder,"reader.pt")
    weights = torch.load(folder/"reader.pt",map_location="cpu",weights_only=True)
    reader = UtilityReader(weights["mean"],weights["scale"],weights["bias"])
    reader.load_state_dict(weights)
    return reader.eval()


@torch.inference_mode()
def legal_coefficients(table,constant,readers):
    w = {k:np.full(len(table),i) for k,i in zip(FIXED,(0.,1.,constant))}
    for arm,reader in readers.items():
        w[arm] = reader(features(table,arm)).cpu().numpy()
    return w


def part(rows,w,arm):
    columns = [*CASE,"role","stratum","seed","risk_motion","risk_signed","risk_anchor"]
    names = [k for k in ("inner_fold","native_wins","history_mse","native_mse") if k in rows]
    return rows[columns+names].assign(arm=arm,**risk_columns(rows,w))


def run():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    crossfit = trusted(CROSSFIT,"source_oof.csv.gz")
    trusted(CROSSFIT,"held.csv.gz")
    src = pd.read_csv(CROSSFIT/"source_oof.csv.gz")
    held = pd.read_csv(CROSSFIT/"held.csv.gz")
    assert set(src.input_sha256).isdisjoint(held.input_sha256)
    fixed = trusted(COVERAGE,"roster.csv.gz")
    distribution = rng_weights(src)
    weights = distribution/src.domain.map(fixed["fixed_risk"]).to_numpy()
    t,q = (torch.tensor(weights*src[k].to_numpy(),dtype=torch.float32) for k in ("align","power"))
    constant = float(opt_coefficient(t.double().sum().item(),q.double().sum().item()))
    clip = np.clip(constant,.05,.95)
    bias = float(np.log(clip/(1-clip)))
    code = ("VALUE_READER.md","fit_value_reader.py","context_data.py")
    spec = OUT/"definition.json"
    write(spec,dict(code={name:digest(ROOT/name) for name in code},crossfit=digest(CROSSFIT/"receipt.json"),
                    crossfit_definition=crossfit["definition"],reference=sorted(FIXED),seeds=SEEDS,
                    constant=constant,source_windows=len(src),updates=STEPS,resampling_unit="original_file",
                    no_held_selection=True))
    out,trained = [],{}
    for seed in SEEDS:
        readers = {}
        for arm in ARMS:
            folder = OUT/str(seed)/arm
            readers[arm] = fit(features(src,arm),t,q,torch.tensor(distribution,dtype=torch.float32),
                               bias,seed,folder)
            trained[f"{seed}/{arm}"] = digest(folder/"receipt.json")
        for table in (src.assign(seed=seed),held.loc[held.seed.eq(seed)]):
            coeff = legal_coefficients(table,constant,readers)
            coeff["offline_oracle"] = opt_coefficient(table["align"],table["power"])
            out.extend(part(table,w,arm) for arm,w in coeff.items())
    scores = pd.concat(out,ignore_index=True)
    assert scores.groupby([*CASE,"seed"]).arm.nunique().eq(len(NAMES)).all()
    for arm,key in (("all_motion","risk_motion"),("all_signed","risk_signed")):
        check = scores[scores.arm.eq(arm)]
        assert np.allclose(check.mse,check[key],atol=2e-7,rtol=8e-4)
    scores.to_csv(OUT/"window_risks.csv.gz",index=False,compression=GZIP)
    save(OUT,definition=digest(spec),fits=trained,new_native_denoises=0,new_confirmation_opened=0)
    print(f"source coefficient {constant:.6f}, {len(scores)} risk rows",flush=True)


if __name__=="__main__":
    run()
