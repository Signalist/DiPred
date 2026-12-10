"""Trace the previously used Poitiers gap to measurement-support regions."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import CACHE, sha_file, write
from episode_data import Support
from fit_measured_scope import OUT as FIT, SEEDS
from fit_operator import predict, restore
from issue_history_response import PureHistory
from issue_source_anchors import reference_batch
from local_context_operator import observed_features, pool, query_features
from poitiers_panel import VELOCITY_RATIO, velocity
from replay_poitiers import ARCHIVE, OUT as PRIOR, FOLD
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from score_components import checked
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"poitiers_support"
REGIONS = ("outer_border","mask_neighborhood","interior")
ARMS = ("expanded_signed","expanded_motion","expanded_blank","visible_signed","shifted_signed","uniform_signed")
STEPS = 480


def region_masks(observed):
    missing = (~observed.all(dim=1)).float().unsqueeze(1)
    near = F.max_pool2d(missing,5,stride=1,padding=2).squeeze(1).bool()
    edge = torch.ones_like(near)
    edge[:,2:-2,2:-2] = False
    region = (edge,near & ~edge,~near & ~edge)
    assert torch.stack(region).sum(dim=0).eq(1).all()
    return dict(zip(REGIONS,region))


@torch.no_grad()
def issue(raw, histories):
    configure()
    x = raw["x"].cuda().contiguous()
    b = raw["shared"]["native"].cuda()*VELOCITY_RATIO
    h = torch.stack([raw["predictions"][str(s)]["strict_full"] for s in SEEDS]).mean(0).cuda()*VELOCITY_RATIO
    u = raw["shared"]["strong_state_history"].cuda()*VELOCITY_RATIO
    history = PureHistory(0)
    center = torch.cat([reference_batch(a,2,c,d,f,[history])[0][:,0]
                        for a,c,d,f in zip(x.split(2),b.split(2),h.split(2),u.split(2))]).cuda()
    helper = Support()
    examples, errors = [torch.cat(fields) for fields in zip(*(observed_features(v,helper) for v in x.split(8)))]
    q,d = query_features(x,center,h,b,x.new_full((len(x),),2))
    ds = dict(c=center)
    motion = pool(torch.cat([x[:,:,t:t+4]-x[:,:,t-1:t+3] for t in (8,12,16)],dim=2))
    motion = motion * (errors.square().mean(dim=2,keepdim=True).sqrt() /
                       motion.square().mean(dim=2,keepdim=True).sqrt().clamp_min(1e-8))
    visible = pool(histories[:,None,8:].cuda().float())
    shifted = visible.roll(shifts=(3,5),dims=(-2,-1))
    uniform = visible.mean(dim=(-2,-1),keepdim=True)
    torch.testing.assert_close(shifted.mean(dim=(-2,-1),keepdim=True),uniform)
    overrides = {"expanded_signed":errors,"expanded_motion":motion,"expanded_blank":errors,
                 "visible_signed":errors*visible,"shifted_signed":errors*shifted,"uniform_signed":errors*uniform}
    fixed = {a:raw["shared"][a] for a in ("native","ordinary_ridge","simple_refit")}
    fixed["measured_mean"] = center.cpu()/VELOCITY_RATIO
    out = []
    for seed in SEEDS:
        source = FIT/str(seed)
        records = read_json(source/"receipt.json")
        for arm,value in overrides.items():
            sibling = arm if arm.startswith("expanded_") else "expanded_signed"
            key = f"{FOLD}/{sibling}"
            root = source/key
            assert sha_file(root/"receipt.json")==records["fits"][key]
            point = predict(restore(root,STEPS),dict(ds,features=(examples,value,q,d)),
                            list(range(len(x))),"solve_blank" if arm.endswith("blank") else "solve_aligned")
            out.append((seed,arm,point/VELOCITY_RATIO))
    out += [(42,k,v) for k,v in fixed.items()]
    return out


def physical(target, forecasts, rows, partitions):
    found = []
    keep = target["mask"]
    y = target["y"]
    for seed,arm,value in forecasts:
        error = (y-value).square().mean(dim=1)
        area_total = keep.sum(dim=(-2,-1))
        whole = (error*keep).sum(dim=(-2,-1))/area_total
        total = torch.zeros_like(whole)
        for name, region in partitions.items():
            filt = keep & region[:,None]
            area = filt.sum(dim=(-2,-1))
            sse = (error*filt).sum(dim=(-2,-1))
            total.add_(sse/area_total)
            values = torch.stack((area/area_total,sse/area.clamp_min(1),sse/area_total),dim=-1)
            for r, parts in zip(rows,values.tolist()):
                for lead,(coverage,mse,contribution) in enumerate(parts,1):
                    found.append(dict(file=r["file"],group=r["group"],origin=r["origin"],arm=arm,seed=seed,
                                      lead=lead,region=name,valid_fraction=coverage,
                                      mse=mse if coverage>0 else np.nan,whole_contribution=contribution))
        torch.testing.assert_close(whole,total,atol=5e-10,rtol=2e-6)
    return pd.DataFrame(found)


def run():
    OUT.mkdir(exist_ok=True)
    freeze = OUT/"definition.json"
    reg, proof, truth = (ARCHIVE/key for key in ("registration.json","issue.json","target.json"))
    stamp = dict(code=sha_file(__file__), protocol=sha_file(ROOT/"EXTERNAL_PROTOCOL.md"),
                 forecast=sha_file(proof), registration=sha_file(reg), prior=sha_file(PRIOR/"receipt.json"),
                 targets=sha_file(truth), seeds=list(SEEDS), training_fold=FOLD, regions=list(REGIONS))
    if not freeze.exists():
        write(freeze,stamp)
    assert read_json(freeze)==stamp
    tag = sha_file(reg)[:20]
    previous = CACHE/f"{tag}-issued.pt"
    recorded = read_json(proof)
    assert recorded["issued_tensor"]==sha_file(previous) and not recorded["labels_read"]
    raw = torch.load(previous,map_location="cpu",weights_only=False)
    assert "y" not in raw
    masks = []
    archive_files = read_json(reg)["archive_identity"]
    for r,x in zip(raw["rows"],raw["x"]):
        raw_source = CACHE/archive_files[r["case"]]["name"]
        observed, valid = velocity(raw_source,r,"observed")
        assert torch.equal(observed*VELOCITY_RATIO,x)
        masks.append(valid)
    observation = torch.stack(masks)
    partitions = region_masks(observation)
    forecasts = issue(raw,observation)
    archive = CACHE/f"{tag}-labels.pt"
    expect = read_json(truth)
    assert expect["labels"]==sha_file(archive) and expect["issue"]==sha_file(proof)
    assert all(not x["excluded_content"] for x in expect["target_ledger"])
    target = torch.load(archive,map_location="cpu",weights_only=True)
    details = physical(target,forecasts,raw["rows"],partitions)
    raw_csv = OUT/"physical_regions.csv.gz"
    details.to_csv(raw_csv,index=False,compression=GZIP)
    whole = details.groupby(["file","origin","arm","seed","lead"]).whole_contribution.sum().reset_index()
    reference = checked(PRIOR,"physical_leads.csv.gz")
    matched = reference.merge(whole,on=["file","origin","arm","seed","lead"],validate="one_to_one")
    parity = (matched.mse-matched.whole_contribution).abs().max().item()
    assert len(matched)==len(whole[~whole.arm.isin(("visible_signed","shifted_signed","uniform_signed"))]) and parity<2e-8
    comparisons = [(x,r) for x in ("measured_mean","expanded_signed","expanded_blank","expanded_motion") for r in
                   ("ordinary_ridge","expanded_blank") if x!=r]
    comparisons += [("visible_signed",r) for r in ("expanded_signed","shifted_signed","uniform_signed","ordinary_ridge")]
    results = []
    for name, data in (*details.groupby("region"),("full",details)):
        if name=="full":
            score = data.groupby(["group","file","arm","seed","origin","lead"]).whole_contribution.sum().groupby(level=["group","file","arm"]).mean()
        else:
            score = data.groupby(["group","file","arm"]).mse.mean()
        panel = score.unstack("arm")
        contributions = data.groupby(["group","file","arm","seed","origin","lead"]).whole_contribution.sum().groupby(level=["group","file","arm"]).mean().unstack()
        for a,b in comparisons:
            result = boot(panel[[a,b]],gain)
            results.append(dict(region=name,arm=a,reference=b,delta_total_mse=(contributions[a]-contributions[b]).mean(),
                                mean_area=data.valid_fraction.mean() if name!="full" else 1.,**result))
    score = OUT/"paired.csv"
    pd.DataFrame(results).to_csv(score,index=False)
    write(OUT/"receipt.json",dict(definition=sha_file(freeze),maximum_original_score_difference=parity,
          new_native_denoises=0,new_confirmation_opened=0,observed_windows=len(observation),
          products={p.name:sha_file(p) for p in (raw_csv,score)}))
    report = pd.DataFrame(results)
    print(report[["region","arm","reference","effect_pct","delta_total_mse","mean_area"]].round(6).to_string(index=False))


if __name__ == "__main__":
    run()
