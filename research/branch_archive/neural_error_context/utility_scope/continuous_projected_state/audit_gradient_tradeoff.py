"""Check early/late gradient interactions on prespecified, actual source originals."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from block_data import assemble
from continuous_head import ContinuousHead,prepare
from fit_continuous import HERE,OUT as CONTINUOUS
from fit_dynamic import setup
from fit_isolated import OUT as ENDPOINT
from fit_phase import GZIP,save,trusted
from fit_shear_transfer import OUT as SCHEDULE
from isolated_head import EndpointHead,packet
from kinematics_data import digest

OUT = HERE/"gradient_audit"


def gradient(net,p,index,truth,scale,mode):
    out,_,_,_ = net(p,index,mode)
    risk = (out-truth[index]).square().mean((1,3,4))/scale[index,None]
    a = risk[:,0].mean()
    b = risk[:,1:].mean()
    named = list(net.named_parameters())
    axes = tuple(w for _,w in named)
    g = torch.autograd.grad(a,axes,retain_graph=True,allow_unused=False)
    h = torch.autograd.grad(b,axes,allow_unused=False)
    groups = {"full":range(len(named)),"initial":tuple(i for i,(k,_) in enumerate(named) if k.startswith("initialize")),
              "decode":tuple(i for i,(k,_) in enumerate(named) if k.startswith("decode"))}
    result = []
    for label,indices in groups.items():
        early,later = (torch.cat([seq[j].flatten().double() for j in indices]) for seq in (g,h))
        combined = (early+19*later)/20
        a1,b1,c1 = (v.norm().item() for v in (early,later,combined))
        angle = (early@later).item()/max(a1*b1,1e-20)
        full_cos = (early@combined).item()/max(a1*c1,1e-20)
        result.append(dict(group=label,early_norm=a1,later_norm=b1,cosine=angle,full_cosine=full_cos,
                           early_share=(a1/20)/max(c1,1e-20),early_objective=a.item(),later_objective=b.item()))
    return result


def source_batches(rows):
    rng = np.random.default_rng(825112)
    for (domain,panel),g in rows.groupby(["domain","panel"],sort=True):
        originals = sorted(g.file.unique(),key=lambda x:sha256(x.encode()).hexdigest())
        available = {file:g.index[g.file.eq(file)].to_numpy() for file in originals}
        for i in range(12):
            chosen = rng.choice(originals,size=min(4,len(originals)),replace=False)
            ix = [int(rng.choice(available[file])) for file in chosen]
            yield domain,panel,i,tuple(ix)


def run():
    OUT.mkdir(exist_ok=True)
    (rows,bank,points),_,alpha,w,identity = assemble()
    anchor = json.loads((SCHEDULE/"42"/"definition.json").read_text())["anchor"]
    fixed = prepare(rows,bank,points,alpha,anchor)[0]
    split = packet(rows,bank,points,alpha,anchor)[0]
    y = bank["y"].cuda()
    scale = y.new_tensor(rows.domain.map(w).to_numpy())
    tests = (("signed_parallel",CONTINUOUS,ContinuousHead,fixed),("boundary_parallel",CONTINUOUS,ContinuousHead,fixed),
             ("endpoint_whole",ENDPOINT,EndpointHead,split),("endpoint_local",ENDPOINT,EndpointHead,split))
    batches = list(source_batches(rows))
    log,receipts,roster = [],{},[]
    for domain,panel,probe,index in batches:
        for i in index:
            roster.append(dict(domain=domain,panel=panel,probe=probe,src_index=i,file=rows.file.iloc[i],origin=rows.origin.iloc[i]))
    for name,root,kind,p in tests:
        folder = root/"42"/name
        trusted(folder,"step480.pt")
        receipts[name] = digest(folder/"receipt.json")
        model = kind(fixed.features.phase.shared.shape[1]).cuda().eval()
        model.load_state_dict(torch.load(folder/"step480.pt",map_location="cpu",weights_only=True))
        for domain,panel,i,index in batches:
            tensor = torch.tensor(index,device=y.device)
            for terms in gradient(model,p,tensor,y,scale,name):
                log.append(dict(domain=domain,panel=panel,probe=i,arm=name,**terms))
    table = pd.DataFrame(log)
    assert np.isfinite(table.select_dtypes(include="number").to_numpy()).all()
    table.to_csv(OUT/"batches.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(roster).to_csv(OUT/"roster.csv.gz",index=False,compression=GZIP)
    result = table.assign(opposed=table.full_cosine.lt(0)).groupby(["domain","panel","arm","group"])[
        ["cosine","full_cosine","early_share","opposed"]].mean().reset_index()
    result.to_csv(OUT/"summary.csv",index=False)
    save(OUT,code=digest(Path(__file__)),data=identity,weights=receipts,source_diagnostic_only=True,updated_weights=False,
         new_native_denoises=0,new_confirmation_opened=0)
    print(result.query('group=="full" and domain!="source"').round(4).to_string(index=False))


if __name__=="__main__":
    setup()
    run()
