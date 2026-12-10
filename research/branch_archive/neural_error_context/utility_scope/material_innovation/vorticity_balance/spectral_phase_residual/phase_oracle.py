"""Separate exact phase reach and the choice of a native or historical donor."""
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from issue_centres import OUTPUT as ARCHIVE
from observed_attention import rows as physical_rows
from spectral_phase_data import load
from phase_transform import BANDS,band_scores,extend,from_positive,positive,relative,rotate,spectrum
from sampling_context.score_context import boot,gain
from score_external import GZIP,METRICS
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"oracle"
DONORS=("native_sign","history_sign","shifted_sign","reversed_sign")
ARMS=("direct_native_phase","direct_history_phase","oracle_phase","oracle_magnitude",*DONORS)
REFERENCES=(("oracle_phase","oracle_magnitude"),("native_sign","history_sign"),("native_sign","shifted_sign"),
            ("native_sign","reversed_sign"),("direct_native_phase","direct_history_phase"))
GRID=torch.linspace(-1.,1.,9)


def cut(m):
    return m.sum((3,4,5,6))


def closed(c,y):
    cross=y*c.conj()
    z=band_scores(cross,cut)
    angle=torch.atan2(z.imag,z.real)
    magnitude=(z.real/band_scores(c.abs().square(),cut).clamp_min(1e-20)).clamp_min(0)
    return rotate(c,extend(angle).unsqueeze(3)),c*extend(magnitude).unsqueeze(3)


def grid(c,y,angles):
    def error(g):
        return band_scores((y-rotate(c,angles*g)).abs().square(),cut)
    gains=GRID.to(c.real)
    costs=torch.stack([error(g) for g in gains],dim=-1)
    alpha=gains[costs.argmin(dim=-1)]
    return rotate(c,angles*extend(alpha).unsqueeze(3))


@torch.no_grad()
def issue(p,selection):
    h=p.base[selection].double()
    b=p.native[selection].double()
    x=p.carrier[selection].double()
    y=p.target[selection].double()
    cfull=spectrum(h)
    c=positive(cfull)
    e=positive(spectrum(y))
    native=relative(c,positive(spectrum(b)))
    history=relative(c,positive(spectrum(x)))
    reverse=relative(c,positive(spectrum(b.flip(2))))
    misplaced=native.roll((2,3),dims=(-2,-1))
    closed_phase,closed_radial=closed(c,e)
    solutions={"oracle_phase":closed_phase,"oracle_magnitude":closed_radial,
               "direct_native_phase":rotate(c,native),"direct_history_phase":rotate(c,history)}
    for key,d in zip(DONORS,(native,history,misplaced,reverse)):
        solutions[key]=grid(c,e,torch.where(d>=0,1.,-1.))
    values={}
    evidence=[]
    original=from_positive(cfull,c)
    torch.testing.assert_close(original,h,atol=1e-12,rtol=1e-10)
    for arm,z in solutions.items():
        v=from_positive(cfull,z)
        torch.testing.assert_close(v.mean(2),h.mean(2),rtol=1e-10,atol=1e-12)
        drift=(z.abs()-c.abs()).abs().max().item()
        if arm!="oracle_magnitude":
            assert drift<1e-12
            torch.testing.assert_close((v-v.mean(2,keepdim=True)).square().mean((1,2,3,4)),
                                       (h-h.mean(2,keepdim=True)).square().mean((1,2,3,4)),rtol=2e-10,atol=1e-12)
        if arm.startswith("oracle_") or arm in DONORS:
            assert ((v-y).square().mean((1,2,3,4))<=(h-y).square().mean((1,2,3,4))+1e-12).all()
        evidence.append((arm,drift))
        values[arm]=v.cpu()
    return values,evidence


def report(all_scores):
    shared=all_scores[(all_scores.rate.eq(1)&all_scores.lead.mod(2).eq(0))|(all_scores.rate.eq(2)&all_scores.lead.le(10))]
    result=[]
    for scope,q,metrics in (("all",all_scores,("mse","dynamic","lag1","lag4")),("shared",shared,("mse",))):
        for (dom,rate),values in pd.concat((q,q.assign(rate=0))).groupby(["modality","rate"]):
            for metric in metrics:
                data=values.groupby(["group","file","arm"])[metric].mean().unstack()
                assert len(data)==16
                for a,b in (*REFERENCES,*[(v,"frozen_base") for v in ARMS]):
                    result.append(dict(domain=dom,rate=rate,scope=scope,metric=metric,arm=a,reference=b,
                                       **boot(data[[a,b]],gain)))
    scores=pd.DataFrame(result)
    scores.to_csv(OUT/"paired.csv",index=False)
    print(scores.query('scope=="all" and rate==0 and metric=="mse"')[["domain","arm","reference","effect_pct","file_lo","file_hi"]]
          .to_string(index=False),flush=True)


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    panels,meta=load()
    all_scores=[]
    checks=[]
    for domain,p in panels.items():
        for n in range(0,len(p.rows),4):
            ix=slice(n,n+4)
            fields,errors=issue(p,ix)
            fields["frozen_base"]=p.base[ix].cpu().double()
            y=p.target[ix].cpu()
            batch=SimpleNamespace(rows=p.rows[ix],target=y,mask=torch.ones_like(y[:,0],dtype=torch.bool))
            scores=physical_rows(batch,fields,42,0)
            all_scores.extend(dict(r,modality=domain,boundary=batch.rows[j//20%len(y)]["boundary"]) for j,r in enumerate(scores))
            checks.extend(dict(domain=domain,block=n,arm=a,max_spectral_magnitude_diff=b) for a,b in errors)
        print(domain,"oracle scored",flush=True)
    raw=pd.DataFrame(all_scores)
    assert len(raw)==2*64*20*(len(ARMS)+1)
    assert not raw.duplicated(["modality","file","rate","origin","arm","lead"]).any()
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(checks).to_csv(OUT/"exact_magnitudes.csv",index=False)
    report(raw)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),transform=sha_file(ROOT/"phase_transform.py"),
          protocol=sha_file(ROOT/"PROTOCOL.md"),issuance=sha_file(ARCHIVE),target_history=meta,
          rows=len(raw),frozen_denoises=0,truth_used_for_oracle_only=True,
          products={p.name:sha_file(p) for p in OUT.glob("*.csv*")}))


if __name__=="__main__":
    main()
