"""Train two matched lead-partition readouts under the original full-window MSE."""

from fit_driven import BASE, OUT as DRIVEN, evaluation_inputs, training_inputs

from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from boundary_edges import Fold
from data_band import MatchedWindows
from edge_state import expand
from episode_model import UNIT
from fit_age_probe import source_observation
from fit_aux_pair import ROOT
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import MONITOR, OUT as EDGE, losses, source_records
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from fit_prefix_adaptation import CHECKPOINTS, OUT as PRIOR, SCORES, inputs, predict
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import RECORD, HiddenArchive
from physical_fields import SCOPES
from physical_scores import fit_scores
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT = ROOT/"lead_partition"
SPLITS = {"separate_first":0,"separate_middle":10}
SEED = 42


class LeadPartition(nn.Module):
    def __init__(self,split):
        super().__init__()
        self.experts = nn.ModuleList()
        for channels,hidden in ((14,10),(15,11)):
            expert = nn.Sequential(nn.Conv2d(16,channels,3,padding=1),nn.SiLU(),
                                   nn.Conv2d(channels,hidden,3,padding=1),nn.SiLU(),nn.Conv2d(hidden,2,1))
            nn.init.zeros_(expert[-1].weight)
            nn.init.zeros_(expert[-1].bias)
            self.experts.append(expert)
        self.register_buffer("separate",torch.tensor([split]),persistent=False)
        self.register_buffer("rest",torch.tensor([x for x in range(20) if x!=split]),persistent=False)

    def forward(self,features,anchor):
        n,_,c,h,w = features.shape
        field = features.new_zeros((n,2,20,h,w))
        spread = []
        for indices,net in zip((self.separate,self.rest),self.experts):
            x = features.index_select(1,indices).reshape(n*len(indices),c,h,w)
            state = net[:-1](x)
            p = net[-1](state).reshape(n,len(indices),2,h,w).transpose(1,2)
            field = field.index_copy(2,indices,p)
            spread.append(state.var(unbiased=False))
        delta = UNIT*expand(field)
        return anchor+delta,delta,torch.stack(spread)


def train(folder,features,frozen,truth,draws,arm,held,stamp):
    if (folder/"receipt.json").exists():
        assert verify(folder)["definition"]==stamp
        return
    folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(SEED)
    model = LeadPartition(SPLITS[arm]).cuda()
    op = torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    start = perf_counter()
    trace,valid = [],[]
    for step,slots in enumerate(draws,1):
        ids = torch.as_tensor(slots,device=truth.device)
        point,delta,variances = model(features[ids],frozen[ids])
        measures = losses(point,truth[ids])
        op.zero_grad(set_to_none=True)
        (measures[0]/UNIT**2).backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(),.8)
        head = [m[-1].weight.grad.norm() for m in model.experts]
        enc = [m[0].weight.grad.norm() for m in model.experts]
        if step==1:
            assert torch.equal(point,frozen[ids]) and min(head)>0
        if step==2:
            assert min(enc)>0
        op.step()
        q = (*measures,delta.square().mean(),*variances,grad,*head,*enc)
        trace.append([step,perf_counter()-start,*torch.stack(q).detach().cpu().tolist()])
        if step in CHECKPOINTS:
            torch.save(model.state_dict(),folder/f"step{step}.pt")
        if step%40==0:
            for panel,legal,anchor in held:
                estimate = predict(model,legal,anchor)
                errors = (estimate-panel.data["y"]).square().mean((1,3,4)).cpu().numpy()
                lead = pd.DataFrame(errors,index=panel.data["rows"].file).groupby(level=0).mean().mean()
                valid.append([step,panel.scope,lead.mean(),lead.iloc[0],lead.iloc[:5].mean(),lead.iloc[-5:].mean()])
    columns = ("step","seconds",*MONITOR,"delta_power","isolated_variance","remaining_variance","gradient",
               "isolated_head","remaining_head","isolated_features","remaining_features")
    table = pd.DataFrame(trace,columns=columns)
    assert np.isfinite(table.to_numpy()).all()
    table.to_csv(folder/"train.csv",index=False)
    pd.DataFrame(valid,columns=("step","scope",*MONITOR)).to_csv(folder/"validation.csv",index=False)
    save_receipt(folder,"receipt.json",definition=stamp,seed=SEED,arm=arm,steps=len(draws),
                 samples=sum(map(len,draws)),source_windows=len(np.unique(draws)),
                 parameters=sum(p.numel() for p in model.parameters()))


def run():
    OUT.mkdir(exist_ok=True)
    earlier = PRIOR/str(SEED)
    old = checked(earlier,"physical_leads.csv.gz")
    competition = checked(DRIVEN/"42_240","physical_leads.csv.gz")
    ordering = checked(earlier,"draws.csv.gz")
    specs = [verify(p) for p in (COVERAGE,BASIS,EXPERTS,AUX)]
    roster = checked(EDGE/"42","roster.csv.gz").query('split=="source"')
    bank,cache = MatchedWindows(),HiddenArchive()
    identity,hashes = reference_receipts()
    mix = weights()
    definition = OUT/"definition.json"
    files = ("fit_lead_partition.py","LEAD_PARTITION_PROTOCOL.md","fit_prefix_adaptation.py")
    write(definition,dict(code={name:sha_file(ROOT/name) for name in files},data=bank.provenance,refs=hashes,
                          issue=sha_file(RECORD/"receipt.json"),earlier=sha_file(earlier/"receipt.json"),
                          seed=SEED,splits=SPLITS,checkpoints=CHECKPOINTS))
    scores,source,fits = [],[],{}
    for fold in range(len(FOLDS)):
        local = Fold(fold,bank.fold(fold))
        packet,truth,schedule,panels = batches(local,cache,fold,*specs[:3])
        ref = FrozenReference(fold,identity)
        aux = auxiliary(fold,specs[3])["forward"]
        fixed,meta = training_inputs(local,fold,cache,packet,truth,ref.replay(packet)[1],mix,aux)
        x = source_observation(local,roster[roster.fold.eq(fold)],meta)
        features = inputs(x,fixed.anchor,x.new_tensor(meta.rate.to_numpy()))["issued_context"]
        draws = schedule[:CHECKPOINTS[-1]]
        before = ordering[ordering.fold.eq(fold)].sort_values(["level_0","level_1"]).slot.to_numpy()
        np.testing.assert_array_equal(before,np.asarray(draws).flatten())
        held = []
        for panel,query,expert in panels:
            if panel.scope not in SCOPES:
                continue
            point = expert if panel.scope==SCOPES[0] else ref.replay(query)[1]
            issued,_,rows = evaluation_inputs(panel,query,fold,point,mix,cache,aux)
            assert set(meta.input_sha256).isdisjoint(rows.input_sha256)
            obs = panel.data["x"]
            legal = inputs(obs,issued.anchor,obs.new_tensor(rows.rate.to_numpy()))["issued_context"]
            held.append((panel,legal,issued.anchor))
            records(scores,panel,fold,BASE,0,SEED,issued.anchor.cpu())
        for arm,split in SPLITS.items():
            folder = OUT/str(fold)/arm
            train(folder,features,fixed.anchor,truth,draws,arm,held,sha_file(definition))
            fits[f"{fold}/{arm}"] = sha_file(folder/"receipt.json")
            for step in CHECKPOINTS:
                checkpoint = folder/f"step{step}.pt"
                assert sha_file(checkpoint)==verify(folder)["products"][checkpoint.name]
                model = LeadPartition(split).cuda().eval()
                model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location="cpu"))
                pred = predict(model,features,fixed.anchor)
                source.append(source_records(meta,pred,truth,fixed.anchor,arm,step))
                for panel,legal,anchor in held:
                    pred = predict(model,legal,anchor)
                    records(scores,panel,fold,arm,step,SEED,pred.cpu())
            print(f"Fold {fold} {arm}: {len(draws)} original issued-context source draws.",flush=True)
    raw = with_columns(pd.DataFrame(scores))
    anchor_parity(raw,old,BASE,BASE)
    all_rows = pd.concat((raw,old[old.arm.eq("issued_context")],
                          competition[competition.arm.isin(SCORES)]),ignore_index=True)
    pairs = [(arm,ref) for arm in SPLITS for ref in (BASE,"issued_context",*SCORES)]
    pairs.append(("separate_first","separate_middle"))
    summary = fit_scores(all_rows,pairs,CHECKPOINTS)
    summary.to_csv(OUT/"paired.csv",index=False)
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(source,ignore_index=True).to_csv(OUT/"source_mse.csv.gz",index=False,compression=GZIP)
    save_receipt(OUT,"receipt.json",definition=sha_file(definition),fits=fits,draw_order_matched=True,
                 new_native_denoises=0,new_confirmation_opened=0)
    important = summary.query('view=="full" and rate==0 and metric in ("mse","first","dynamic")')
    print(important[important.reference.isin((BASE,"issued_context","separate_middle"))][
        ["scope","checkpoint","arm","reference","metric","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
