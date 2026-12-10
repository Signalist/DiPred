"""Compare the already fitted continuation immediately before and after projection."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from causal_transport import ARMS, OUT as FIT, CausalHead, banks
from fit_block_state import SEEDS
from fit_dynamic import setup
from fit_phase import GZIP, points, save, trusted
from kinematics_data import digest
from score_phase import pairs

from fit_local_transition import HERE, METRICS, projection, record

OUT = HERE / "archived_projection"


class AuditedHead(CausalHead):
    def decode_velocity(self, latent, scale, shape):
        self.unprojected = super().decode_velocity(latent, scale, shape)
        return self.unprojected


@torch.inference_mode()
def replay(books):
    raw, terms, fits = [], [], {}
    for seed in SEEDS:
        for arm in ARMS:
            folder = FIT/str(seed)/arm
            trusted(folder,"step480.pt")
            fits[f"{seed}/{arm}"] = digest(folder/"step480.pt")
            net = AuditedHead(books[0][-1].features.phase.shared.shape[1]).cuda().eval()
            net.load_state_dict(torch.load(folder/"step480.pt",map_location="cpu",weights_only=True))
            start = len(raw)
            for rows, fields, p in books:
                truth, base, diff = fields["y"], p.anchor.cpu(), p.raw_difference.cpu()
                idx = torch.arange(len(base),device=p.anchor.device)
                emitted, decoded = [], []
                for j in idx.split(12):
                    _, official, _ = net(p,j,arm)
                    decoded.append(net.unprojected.cpu())
                    emitted.append(official.cpu())
                original, learned = torch.cat(decoded), torch.cat(emitted)
                zero = torch.zeros_like(learned[:, :, :1])
                raw_add = torch.cat((zero,original),2)
                mean_removed = torch.cat((zero,original-original.mean(2,keepdim=True)),2)
                replayed = torch.cat((zero,projection(original,diff[:,:,1:])),2)
                torch.testing.assert_close(learned,replayed,atol=3e-7,rtol=1e-4)
                for label, action in (
                    ("none",torch.zeros_like(learned)),("raw",raw_add),("demeaned",mean_removed),("projected",learned)
                ):
                    record(raw,terms,rows,truth,base,action,diff,f"{arm}_{label}",480,seed)
            for row in raw[start:]:
                row["seed"] = seed
    return pd.DataFrame(raw), pd.concat(terms,ignore_index=True).rename(columns={"fold":"seed"}), fits


def summarize(raw, terms):
    target = ["domain","panel","arm","file"]
    a = points(raw).groupby(target)[list(METRICS)].mean()
    t = terms.groupby([*target,"metric"])[["mse","base","alignment","energy"]].mean()
    a = a.join(t.mse.unstack().drop(columns="entire"))
    a.reset_index().to_csv(OUT/"files.csv.gz",index=False,compression=GZIP)
    t.reset_index().to_csv(OUT/"file_terms.csv.gz",index=False,compression=GZIP)
    rng, summary = np.random.default_rng(70021), []
    for (domain,panel), z in a.groupby(level=target[:2]):
        for arm in ARMS:
            arms = z.droplevel(target[:2])
            for u,v in (("raw","none"),("demeaned","raw"),("projected","demeaned"),("projected","raw"),("projected","none")):
                p, q = [arms.xs(f"{arm}_{stage}",level="arm") for stage in (u,v)]
                assert p.index.equals(q.index)
                for col in a.columns:
                    data = pairs(p,q,col,rng)
                    if data:
                        summary.append(dict(domain=domain,panel=panel,head=arm,arm=u,reference=v,metric=col,**data))
    report = pd.DataFrame(summary)
    report.to_csv(OUT/"paired.csv",index=False)
    print(report.query('domain!="source" and head=="causal_direct" and metric in ["lead2","lag1_to_2","mse"]')
           [["panel","arm","reference","metric","effect_pct","group_lo","group_hi"]].round(3).to_string(index=False))


if __name__ == "__main__":
    setup()
    OUT.mkdir(exist_ok=True)
    _, _, _, known, identity = banks()
    rows, terms, fits = replay(known)
    rows.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    terms.to_csv(OUT/"terms.csv.gz",index=False,compression=GZIP)
    summarize(rows,terms)
    save(OUT,code=digest(Path(__file__)),projector=digest(HERE/"fit_local_transition.py"),data=identity,
         fits=fits,updates=0,new_native_denoises=0,new_confirmation_opened=0)
