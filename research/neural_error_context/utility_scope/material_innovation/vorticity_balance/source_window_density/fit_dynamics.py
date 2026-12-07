"""Match the denser C-centered readout against actual spatial state propagation."""
import argparse
from math import sqrt

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import sha_file, write
from canonical_fields import source
from fit_coordinate import STEPS, issue
from fit_density import OUT as FIT, ROOT, matched_draws, prepared, training_source
from fit_signed_state import inputs, readouts
from run_innovations import read_json
from score_external import GZIP
from signed_state_model import COMMON_SCALE, SignedState
from train_prefix import configure


OUT = ROOT/"dynamics"
MODES = {"one_no_support":(1, "no_support"), "four_no_support":(4, "no_support"),
         "four_signed":(4, "fixed"), "four_zero_native":(4, "zero_native")}


class SpatialState(SignedState):
    def __init__(self, history):
        super().__init__()
        self.history = history

    def forward(self, obs, error, query, scale, _):
        h = F.silu(self.observe(obs))
        e = F.silu(self.error(error))
        initial = self.initialize(torch.cat((h,e),dim=1)).tanh()
        view = F.silu(self.query(query))
        ch = view.size(1)
        current = F.conv3d(view,self.encode.weight[:,:ch],self.encode.bias,padding=self.encode.padding)
        state_kernel = self.encode.weight[:,ch:,0]
        memory = [initial]*self.history
        summaries, width = [], initial.size(1)
        for timestep, v in zip(current.unbind(2), view.unbind(2)):
            if self.history==1:
                previous = memory[0]
            else:
                shared = torch.stack(memory,dim=2)
                logits = (shared*v[:,:width].unsqueeze(2)).sum(1,keepdim=True)/sqrt(width)
                previous = (shared*logits.softmax(2)).sum(2)
            proposed, gate = (timestep + F.conv2d(previous,state_kernel,padding=1)).chunk(2,dim=1)
            retain = gate.sigmoid()*.98+.01
            updated = retain*previous+(1-retain)*proposed.tanh()
            summaries.append(updated)
            memory = [*memory[1:],updated]
        state = torch.stack(summaries,dim=2)
        q = self.output(F.silu(self.decode(torch.cat((state,view),dim=1))))
        return F.interpolate(q*scale,size=(20,32,64),mode="trilinear",align_corners=True), state


def train(bank, order, label, folder, stamp, seed):
    folder.mkdir(exist_ok=True,parents=True)
    p = folder/"receipt.json"
    if p.exists():
        saved = read_json(p)
        assert saved["definition"]==stamp and read_json(folder/"order.json")==order
        assert all(sha_file(folder/k)==v for k,v in saved["products"].items())
        return
    history, sources = MODES[label]
    torch.manual_seed(seed)
    model = SpatialState(history).cuda()
    assert sum(p.numel() for p in model.parameters())==21542
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.001)
    center, features, target = bank
    log = []
    for step, ids in enumerate(order,1):
        d, state = model(*(t[ids] for t in features),sources)
        error = ((center[ids]+d-target[ids])/COMMON_SCALE).square()
        if step==1:
            assert not d.count_nonzero().item()
        optimizer.zero_grad(set_to_none=True)
        error.mean().backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        internal = model.encode.weight.grad[:,model.query.out_channels:].norm()
        query, support = (l.weight.grad.norm() for l in (model.query,model.error))
        if step==2:
            assert internal.item()>0 and query.item()>0
            assert (support.item()>0)==(sources!="no_support")
        optimizer.step()
        values = (error.mean(),error[:,:,:1].mean(),error[:,:,:5].mean(),error[:,:,-5:].mean(),
                  norm,internal,query,support,d.square().mean(),state.var())
        log.append([step,*torch.stack(values).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(model.state_dict(),folder/f"step{step}.pt")
    assert np.isfinite(log).all()
    labels = ["step","mse","first","early5","late5","grad","state_grad","query_grad","support_grad","energy","state_var"]
    pd.DataFrame(log,columns=labels).to_csv(folder/"train.csv",index=False)
    write(folder/"order.json",order)
    write(p,dict(definition=stamp,parameters=21542,updates=len(order),history=history,
                 products={f.name:sha_file(f) for f in folder.iterdir() if f!=p}))


def evaluate(registered, variants, sample, fitted, seed):
    base, more, all_, folder = registered
    old = all_["old"]
    raw, moments, fits = [], [], {}
    for fold, (indices, held, center, _) in variants.items():
        issued = sample[str(fold)]
        added, anchor = issued["indices"],issued["fields"].cuda()
        order = matched_draws(old["rows"],more["rows"],indices,added,seed+fold)["added"]
        old_path = base/str(fold)/"added/no_support"
        assert read_json(old_path/"order.json")==order
        assert sha_file(old_path/"receipt.json")==fitted["fits"][f"{fold}/added/no_support"]
        sets = [("old",old,held)]
        if fold==0:
            p = all_["expanded"]
            sets.append(("expanded",p,list(range(len(p["x"])))))
        for label,(history, sources) in MODES.items():
            path = folder/str(fold)/label
            bank = prepared(old,more,indices,added,center,anchor,sources)
            train(bank,order,label,path,sha_file(folder/"definition.json"),seed)
            proof = read_json(path/"receipt.json")
            fits[f"{fold}/{label}"] = sha_file(path/"receipt.json")
            for step in STEPS:
                weight = path/f"step{step}.pt"
                assert sha_file(weight)==proof["products"][weight.name]
                model = SpatialState(history).cuda().eval().requires_grad_(False)
                model.load_state_dict(torch.load(weight,map_location="cuda",weights_only=True))
                for tag,panel,test in sets:
                    pred, signed = issue(panel,test,model,sources)
                    batch = inputs(panel,test)
                    raw.extend(readouts(batch,pred,label,step,seed,tag,fold))
                    for r, a in zip(batch.rows,signed.tolist()):
                        moments.extend(dict(panel=tag,file=r["file"],group=r["group"],rate=r["rate"],boundary=r["boundary"],
                            seed=seed,checkpoint=step,arm=label,lead=i,anchor_mse=x[0],twice_dot=x[1],energy=x[2])
                            for i,x in enumerate(a,1))
            print(seed,fold,label,"fit and evaluated",flush=True)
    return pd.DataFrame(raw),pd.DataFrame(moments),fits


def main(seed):
    configure()
    torch.set_num_threads(4)
    reference = FIT/str(seed)
    prov = reference/"receipt.json"
    fitted = read_json(prov)
    all_, variants, stamps = source()
    added, issued = training_source()
    dst = OUT/str(seed)
    dst.mkdir(exist_ok=True,parents=True)
    spec = dst/"definition.json"
    meta = dict(code=sha_file(__file__),protocol=sha_file(ROOT/"DYNAMICS.md"),source=stamps,
                reference=sha_file(prov),training_source=fitted["definition"],seed=seed,
                steps=list(STEPS),arms={k:list(v) for k,v in MODES.items()})
    if spec.exists():
        assert meta==read_json(spec)
    else:
        write(spec,meta)
    raw, terms, fits = evaluate((reference,added,all_,dst),variants,issued,fitted,seed)
    keys = ["panel","file","boundary","rate","arm","checkpoint","seed"]
    assert not raw.duplicated(keys+["lead"]).any() and raw.groupby(keys).lead.nunique().eq(20).all()
    raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),late5=raw.mse.where(raw.lead.ge(16))
               ).to_csv(dst/"physical_leads.csv.gz",index=False,compression=GZIP)
    terms.to_csv(dst/"signed_leads.csv.gz",index=False,compression=GZIP)
    write(dst/"receipt.json",dict(definition=sha_file(spec),fits=fits,parallel=sha_file(prov),updates=len(fits)*STEPS[-1],
        new_native_denoises=0,new_confirmation_opened=0,
        products={n:sha_file(dst/n) for n in ("physical_leads.csv.gz","signed_leads.csv.gz")}))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    main(parser.parse_args().seed)
