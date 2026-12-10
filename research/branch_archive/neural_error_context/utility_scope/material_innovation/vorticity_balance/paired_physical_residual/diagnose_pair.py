"""Assess signed cross-clock error directions on disjoint source and evaluation files."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from fit_episode import assemble, strategy
from fit_horizon_state import save_receipt
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from paired_windows import common_values, paired_indices, time_sites
from ridge_data import FOLDS
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
EPS = 1e-12
RANKS = (4, 8)
METRICS = ("individual", "cross", "spatial_shift")


@dataclass
class PairData:
    rows: pd.DataFrame
    residual: tuple
    delayed: torch.Tensor
    features: dict


def feature_sites(x):
    return x.flatten(1, 2).flatten(2).transpose(1, 2).double()


def pack(p, ids, history, center, proxy, dynamic):
    u = assemble(p, ids, history, center, proxy, None)
    rows = p.data["rows"].iloc[ids].reset_index(drop=True)
    fast, slow = paired_indices(rows)
    a, b = common_values(p.data["y"][ids], rows, exact=True)
    e = (a-u.anchor[fast, :, 1::2], b-u.anchor[slow, :, :10])
    features = {}
    for label, observed in (("signed", u.outcomes), ("absolute", u.outcomes.abs())):
        lookup = torch.cat((u.history_features.mean(dim=2), observed.flatten(1, 2)), dim=1).asinh()
        f = common_values(torch.cat((u.current, u.physics), dim=1), rows)
        features[label] = tuple(torch.cat((feature_sites(q), lookup[ix].flatten(2).transpose(1, 2).double()), dim=-1)
                                for q, ix in zip(f, (fast, slow)))
    return PairData(rows.iloc[fast][["file", "group", "boundary"]].reset_index(drop=True),
                    tuple(time_sites(v, dynamic=dynamic) for v in e),
                    time_sites(e[1].roll(16, dims=-1), dynamic=dynamic), features)


def join(parts):
    rows = pd.concat([p.rows.assign(file=str(i)+":"+p.rows.file) for i,p in enumerate(parts)], ignore_index=True)
    residual = tuple(torch.cat([p.residual[clock] for p in parts]) for clock in (0,1))
    features = {k:tuple(torch.cat([p.features[k][i] for p in parts]) for i in (0,1)) for k in parts[0].features}
    return PairData(rows, residual, torch.cat([p.delayed for p in parts]), features)


def weights(data, mask):
    files = data.rows.file[mask]
    count = files.map(files.value_counts()).to_numpy()
    w = data.residual[0].new_tensor(1./count)
    return w/w.sum()


def moment(a, b, w):
    return torch.einsum("nai,naj,n->ij", a, b, w) / a.shape[1]


def matrices(data, mask):
    a,b = (v[mask] for v in data.residual)
    w = weights(data, mask)
    avg = (moment(a, a, w) + moment(b, b, w)) / 2
    c = moment(a, b, w)
    wrong = moment(a, data.delayed[mask], w)
    return dict(individual=avg, cross=(c+c.mT)/2, spatial_shift=(wrong+wrong.mT)/2)


def ridge(data, mask, clock, arm):
    x, y = data.features[arm][clock][mask], data.residual[clock][mask]
    w = weights(data, mask)
    mu = (x.mean(dim=1)*w[:,None]).sum(0)
    offset = (y.mean(dim=1)*w[:,None]).sum(0)
    s = ((x-mu).square().mean(dim=1)*w[:,None]).sum(0).sqrt().clamp_min(.01)
    x = (x-mu)/s
    cov = moment(x, x, w)
    coef = torch.linalg.solve(cov + .05*torch.eye(len(cov), device=x.device, dtype=x.dtype),
                              moment(x, y-offset, w))
    return mu, offset, s, coef


def prediction(model, x):
    mu, offset, s, coef = model
    return ((x-mu)/s)@coef + offset


def evaluate(data, mask, basis, fits, *, scope, fold, half, stratum):
    a,b = (v[mask] for v in data.residual)
    meta = data.rows.loc[mask]
    result = []
    eps = (a.square()+b.square()).mean((1,2))/2
    for mode, space in basis.items():
        for r in RANKS:
            q = space[:, -r:]
            coeff = dict(zip((1,2), (a@q, b@q)))
            oracle_energy = (coeff[1].square()+coeff[2].square()).mean(1).sum(1)/(2*a.shape[-1])
            cross_energy = (coeff[1]*coeff[2]).mean(1).sum(1)/a.shape[-1]
            assert (oracle_energy <= eps+1e-10).all()
            assert (cross_energy.abs() <= oracle_energy+1e-10).all()
            for arm, model in fits.items():
                recon, bounded = [], []
                for i,(y,m) in enumerate(zip((a,b),model)):
                    pred = prediction(m, data.features[arm][i][mask])
                    projected = pred@q@q.mT
                    recon.append((pred-y).square().mean((1,2)))
                    bounded.append((projected-y).square().mean((1,2)))
                raw = torch.stack((eps, oracle_energy, cross_energy, (recon[0]+recon[1])/2,
                                   (bounded[0]+bounded[1])/2), dim=1).cpu().tolist()
                for stamp,(base, oracle, cross, direct, fitted) in zip(meta.to_dict("records"),raw):
                    result.append(dict(**stamp, scope=scope, fold=fold, half=half, stratum=stratum, rank=r,
                                       subspace=mode, readout=arm, base=base, oracle_energy=oracle,
                                       cross_energy=cross, direct_mse=direct, projected_mse=fitted))
    return result


@torch.inference_mode()
def run(role):
    torch.backends.cuda.matmul.allow_tf32 = False
    data, archive = MatchedWindows(), HiddenArchive()
    out = ROOT / "diagnostic" / role
    out.mkdir(exist_ok=True, parents=True)
    records, stability = [], []
    source_identity = []
    for fold, _ in enumerate(FOLDS):
        a,b,targets,matches,_,cutoff,*_ = data.fold(fold)
        n = len(a.data["rows"])
        ids = matched_ids(matches,n)
        parts = ((a,ids["measured"]), (b,[i-n for i in ids["numerical"]]))
        if role == "measured":
            parts = parts[:1]
        center, proxy = strategy(role,fold,42,cutoff)
        observed = {k for p, slots in parts for k in tensor_keys(p.data["x"][slots])}
        source_identity.append(sorted(observed))
        for p in targets:
            assert observed.isdisjoint(tensor_keys(p.data["x"]))
        for dynamic in (True, False):
            train = join([pack(p,slots,archive,center,proxy,dynamic) for p,slots in parts])
            held = [(p.scope,pack(p,slice(None),archive,center,proxy,dynamic)) for p in targets]
            groups = sorted(train.rows.group.unique())
            halves = (groups[::2], groups[1::2])
            for half in (0,1,2):
                mask = train.rows.group.isin(halves[half]).to_numpy() if half<2 else train.rows.file.notna().to_numpy()
                m = matrices(train,mask)
                fits = {name:tuple(ridge(train,mask,i,name) for i in (0,1)) for name in ("signed","absolute")}
                axes = {name:torch.linalg.eigh(c)[1] for name,c in m.items()}
                if half<2:
                    different = matrices(train,~mask)
                    scope = ("disjoint_source",train,~mask)
                    for name,c in m.items():
                        t = different[name]
                        val = ((c*t).sum()/(c.norm()*t.norm()).clamp_min(EPS)).item()
                        stability.append(dict(role=role,fold=fold,half=half,dynamic=dynamic,matrix=name,cosine=val))
                    label,tested,m_test = scope
                    records.extend(evaluate(tested,m_test,axes,fits,scope=label,fold=fold,half=half,stratum="dynamic" if dynamic else "full"))
                else:
                    for label,tested in held:
                        keep = tested.rows.file.notna().to_numpy()
                        records.extend(evaluate(tested,keep,axes,fits,scope=label,fold=fold,half=half,stratum="dynamic" if dynamic else "full"))
        print("matched covariance, disjoint groups and legal readouts", role, fold, flush=True)
    pd.DataFrame(records).to_csv(out/"raw.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(stability).to_csv(out/"stability.csv",index=False)
    table=pd.DataFrame(records)
    cols=["base","oracle_energy","cross_energy","direct_mse","projected_mse"]
    keys=["scope","half","stratum","rank","subspace","readout"]
    summary=table.groupby(keys+["file"])[cols].mean().groupby(level=keys).mean()
    summary.assign(oracle_pct=100*summary.oracle_energy/summary.base, cross_pct=100*summary.cross_energy/summary.base,
                   legal_pct=100*(1-summary.projected_mse/summary.base),
                   free_legal_pct=100*(1-summary.direct_mse/summary.base)).to_csv(out/"summary.csv")
    save_receipt(out,"receipt.json",code=sha_file(__file__),pair_adapter=sha_file(ROOT/"paired_windows.py"),
                 source=data.provenance,source_observation_hashes=source_identity,
                 native=sha_file(RECORD/"receipt.json"),ranks=RANKS,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role",choices=("mixed","measured"),default="mixed")
    args=parser.parse_args()
    configure()
    run(args.role)
