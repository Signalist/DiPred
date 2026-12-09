"""Train matched mixed neural heads with separate fine bands and issue held forecasts."""

import argparse

import numpy as np
import pandas as pd
import torch

from band_readout import ARMS, BandReadout, features
from boundary_data import HALF, load_fold
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from generator import draw
from issue_boundary import prepare
from matched_training import STEPS, fit_model, forecast, pick
from run_gradient_probe import CACHE, HERE, OUT, PREVIOUS, SOURCE, TRANSFER, archive, point_scores
from run_numerical_refit import join
from score_innovation_assay import METRICS, files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

BAND = HERE / "band_fit"


def numeric(record, anchor, fold):
    packet = dict(observed=record["x"], native=record["b"], history=record["h"],
                  hidden=anchor, rate=torch.tensor([p["rate"] for p in record["rows"]]))
    return features(prepare(packet, HALF / str(fold) / "auxiliary" / "outer"))


def issue_checkpoint(path, key, ready):
    trusted(path.parent, path.name)
    mode, feature = ARMS[key]
    net = BandReadout().cuda().eval()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return forecast(net, ready, mode, feature)


def summarize(raw):
    data = raw.assign(first=raw.mse.where(raw.lead.eq(1)), early5=raw.mse.where(raw.lead.le(5)),
                      late5=raw.mse.where(raw.lead.ge(16)))
    results, absolute = [], []
    for (scope, checkpoint), group in data.groupby(["scope", "checkpoint"]):
        for seed, table in [(0,group), *((s,g) for s,g in group.groupby("seed"))]:
            keys = [*METRICS,"alignment","energy","utility"]
            metrics = files(table, ["arm"], keys)
            absolute.append(metrics.groupby("arm").mean().reset_index().assign(
                scope=scope, checkpoint=checkpoint, seed=seed))
            for measure in METRICS[:-1]:
                wide = metrics[measure].unstack("arm")
                for arm in ("fine", "fine_no_auxiliary"):
                    for ref in ("joint","reference","cartesian_signed","mixed_coarse","measured_detail",
                                "native","simple_refit","fine_no_auxiliary"):
                        if arm != ref and arm in wide and ref in wide and wide[[arm,ref]].notna().all().all():
                            results.append(dict(scope=scope, checkpoint=checkpoint, seed=seed, metric=measure,
                                                arm=arm, reference=ref, **boot(wide[[arm,ref]],gain)))
    return pd.DataFrame(results), pd.concat(absolute, ignore_index=True)


def fit(seed):
    setup()
    torch.set_num_threads(4)
    root = BAND / str(seed)
    root.mkdir(parents=True, exist_ok=True)
    prior = trusted(PREVIOUS / "numerical_refit", "physical_leads.csv.gz")
    probe = trusted(OUT, "physical_leads.csv.gz")
    note = trusted(TRANSFER, "registration.csv")
    packet_path = archive(note, "packet_file", "packet_sha256")
    label_path = archive(note, "targets_file", "targets_sha256")
    collection = torch.load(packet_path, map_location="cpu", weights_only=True)
    trusted(SOURCE, "files.csv")
    registry = pd.read_csv(SOURCE / "files.csv")
    issued = []
    for row in registry.itertuples(index=False):
        j = int(row.fold)
        stage = root / str(j)
        target = torch.load(archive(row._asdict(), "targets", "label_sha256"), map_location="cpu", weights_only=True)
        source = torch.load(archive(row._asdict(), "file", "data"), map_location="cpu", weights_only=True)
        measured, identity = load_fold(j)
        f, y, _ = measured["fitting"]
        true_source = torch.cat((y,target)).cuda()
        a = features(measured["fitting"])
        n = numeric(source, source["hidden"], j)
        train = join(a,n)
        del a,n
        held = features(measured["held"])
        num_draw = draw(pd.DataFrame(source["rows"]),384,seed)
        piv_draw = draw(pd.DataFrame(f["rows"]),384,seed)
        indices = [np.r_[i[:2],k[:2]+len(y)] for i,k in zip(piv_draw,num_draw)]
        stage.mkdir(exist_ok=True)
        pd.DataFrame(indices).to_csv(stage / "mixed_order.csv",header=False,index=False)
        if seed == 42:
            overlap = PREVIOUS / "numerical_refit" / str(j)
            archived = trusted(overlap, "mixed_order.csv")
            np.testing.assert_array_equal(pd.read_csv(overlap / "mixed_order.csv",header=None).to_numpy(), indices)
            paired_path = CACHE / archived["forecast_cache"]
            assert filestamp(paired_path) == archived["forecast_issue"]
            previous = torch.load(paired_path,map_location="cpu",weights_only=True)
        routes = ["fine","fine_no_auxiliary"] if seed == 42 else list(ARMS)
        first, base, factor = pick(train, "aligned", slice(0,4))
        check = BandReadout().cuda()
        with torch.no_grad():
            assert torch.equal(check(first,base,factor,"fine")[0], base)
        del check, first, base, factor
        runs = {key: fit_model(BandReadout,*ARMS[key],train,held,true_source,indices,stage/key,seed)[0]
                for key in routes}
        # Finite first updates and exact starting equality are also checked by fit_model.
        panels = {"measured_original":{s:{key:r[s] for key,r in runs.items()} for s in STEPS}}
        for tag, rec in collection.items():
            key, scope = tag.split("/")
            if int(key) != j:
                continue
            evaluate = numeric(rec, rec["direct"], j)
            panels[scope] = {s:{key:issue_checkpoint(stage/key/f"step{s}.pt",key,evaluate) for key in routes}
                             for s in STEPS}
        for scope, checkpoints in panels.items():
            anchor = measured["held"][0]["hidden"] if scope == "measured_original" else collection[f"{j}/{scope}"]["direct"]
            for step, points in checkpoints.items():
                if seed == 42:
                    points["joint"] = previous[scope][step]["mixed_detail"]
                for name in ("fine","fine_no_auxiliary"):
                    remaining = torch.nn.functional.avg_pool3d(points[name]-anchor,(1,8,8))
                    assert remaining.abs().max() < 8e-8
        where = CACHE / f"fine-band-refit-{seed}-{j}.pt"
        torch.save(panels,where)
        save(stage, seed=seed, fold=j, issue=where.name, issue_sha256=filestamp(where),
             source_measured=len(y), source_numerical=len(target), origins=identity["reference_binding"],
             updates=len(routes)*384, models=len(routes))
        issued.append(dict(fold=j, issue=where.name, issue_sha256=filestamp(where)))
        print("Band training and issuance",seed,j,flush=True)
        del train,held,evaluate,source,true_source,target
    # Held numerical labels are loaded after all predictions have been issued.
    targets = torch.load(label_path,map_location="cpu",weights_only=True)
    raw = []
    for m in issued:
        j = m["fold"]
        q = torch.load(archive(m,"issue","issue_sha256"),map_location="cpu",weights_only=True)
        measured,_ = load_fold(j)
        for scope, forecasts in q.items():
            if scope == "measured_original":
                p,y,_ = measured["held"]
                a = p["hidden"]
            else:
                p,y = collection[f"{j}/{scope}"],targets[f"{j}/{scope}"]
                a = p["direct"]
            for step, ways in forecasts.items():
                out = point_scores(p,y,a,{"reference":a,**ways},scope,j)
                raw.append(out.assign(checkpoint=step,seed=seed))
    history = pd.read_csv(OUT/"physical_leads.csv.gz",low_memory=False).query(
        'arm in ["cartesian_signed","measured_detail","native","simple_refit"]')
    coarse = pd.read_csv(PREVIOUS/"numerical_refit"/"physical_leads.csv.gz",low_memory=False).query(
        'arm=="mixed_coarse"')
    result = pd.concat([*raw, coarse.assign(seed=seed),
                        *(history.assign(seed=seed,checkpoint=s) for s in STEPS)],ignore_index=True)
    keys = ["scope","file","group","fold","boundary","rate","seed","lead","arm","checkpoint"]
    assert not result.duplicated(keys).any()
    result.to_csv(root/"physical_leads.csv.gz",index=False,compression=GZIP)
    summary,absolute = summarize(result)
    summary.to_csv(root/"paired.csv",index=False)
    absolute.to_csv(root/"absolute.csv",index=False)
    models = (2 if seed==42 else 3)*3
    save(root, code=filestamp(__file__), model=filestamp(HERE/"band_readout.py"), protocol=filestamp(HERE/"BAND_PROTOCOL.md"),
         prior=prior["products"]["physical_leads.csv.gz"], probe=probe["products"]["physical_leads.csv.gz"],
         archive=note["packet_sha256"], seed=seed, models=models, updates=models*384,
         new_native_denoises=0,new_confirmation_opened=0)
    print(summary.query('seed==0 and checkpoint==384 and metric=="mse"')[
        ["scope","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


def combined(seeds):
    raw = []
    for seed in seeds:
        r = BAND / str(seed)
        trusted(r,"physical_leads.csv.gz")
        raw.append(pd.read_csv(r/"physical_leads.csv.gz",low_memory=False))
    data = pd.concat(raw,ignore_index=True)
    summary,absolute = summarize(data)
    root = BAND/"replication"
    root.mkdir(exist_ok=True)
    data.to_csv(root/"physical_leads.csv.gz",index=False,compression=GZIP)
    summary.to_csv(root/"paired.csv",index=False)
    absolute.to_csv(root/"absolute.csv",index=False)
    save(root, seeds=seeds, source=[filestamp(BAND/str(s)/"receipt.json") for s in seeds],
         code=filestamp(__file__), new_native_denoises=0,new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,default=42)
    cli.add_argument("--combine",type=int,nargs="+")
    args = cli.parse_args()
    if args.combine:
        combined(args.combine)
    else:
        fit(args.seed)
