"""Fit the same two-direction velocity reader with matched observed-error controls."""

from fit_driven import BASE, OUT as DRIVEN, evaluation_inputs, training_inputs

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from boundary_edges import Fold
from data_band import MatchedWindows
from driven_state import predict
from episode_model import UNIT, coarse
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import MONITOR, OUT as EDGE, losses, source_records
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import RECORD, HiddenArchive
from momentum_reader import AGES_04, ARMS, MomentumReader, build_reader
from physical_fields import KEYS, SCOPES, geometry
from physical_scores import fit_scores
from probe_interaction import OUT as DIAGNOSIS, ROOT, SOURCE, source_fields, source_geometry
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from support_age import estimate, physical_history, positions
from train_prefix import configure

STEPS = (120, 240)
SEED = 42


@torch.inference_mode()
def audit_observations(x, rate, short):
    visible = coarse(physical_history(x[:2], rate[:2]))
    previous = estimate(short, visible, AGES_04, 1)[0]
    masks, _ = positions(x.device, AGES_04, 1)
    for i, slots in enumerate(masks):
        change = visible.clone()
        blocked = ~torch.isin(torch.arange(visible.shape[2], device=x.device), slots)
        change[:, :, blocked] += .25
        torch.testing.assert_close(estimate(short, change, AGES_04, 1)[0][:,:,i], previous[:,:,i], atol=0, rtol=0)


def fit(folder, legal, target, draws, held, arm, checkpoints, definition):
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    net = MomentumReader().cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.00065, weight_decay=.001)
    trace, risk = [], []
    timer = perf_counter()
    for step, selected in enumerate(draws, 1):
        i = torch.as_tensor(selected, device=target.device)
        forecast, adjustment, state, attention = net(legal, i, arm)
        error = losses(forecast, target[i])
        optimizer.zero_grad(set_to_none=True)
        (error[0]/UNIT**2).backward()
        gradient = torch.nn.utils.clip_grad_norm_(net.parameters(), .8)
        grads = [layer.weight.grad.norm() for layer in (net.head[-1], net.query[0], net.key, net.value)]
        if step==1:
            assert torch.equal(forecast, legal.anchor[i]) and grads[0] > 0
        if step==2:
            assert min(grads)>0
        optimizer.step()
        entropy = -(attention.clamp_min(1e-12).log()*attention).sum(2).mean()
        values = (*error, adjustment.square().mean(), state.var(unbiased=False), entropy, gradient, *grads)
        trace.append([step, perf_counter()-timer, *torch.stack(values).detach().cpu().tolist()])
        if step in checkpoints:
            torch.save(net.state_dict(), folder/f"step{step}.pt")
        if step % 40 == 0:
            for panel, packet in held:
                value, _ = predict(net, packet, arm)
                frame = (value-panel.data["y"]).square().mean((1,3,4)).cpu().numpy()
                a = pd.DataFrame(frame, index=panel.data["rows"].file.to_numpy()).groupby(level=0).mean().mean()
                risk.append([step, panel.scope, a.mean(), a.iloc[0], a.iloc[:5].mean(), a.iloc[-5:].mean()])
    names = ("step", "seconds", *MONITOR, "correction_energy", "state_variance", "attention_entropy", "grad",
             "output_grad", "query_grad", "key_grad", "value_grad")
    stats = pd.DataFrame(trace, columns=names)
    assert np.isfinite(stats.to_numpy()).all()
    stats.to_csv(folder/"train.csv", index=False)
    if risk:
        pd.DataFrame(risk, columns=("step","scope",*MONITOR)).to_csv(folder/"validation.csv", index=False)
    save_receipt(folder, "receipt.json", definition=definition, arm=arm, seed=SEED,
                 parameters=sum(w.numel() for w in net.parameters()), updates=len(draws),
                 distinct_windows=len(np.unique(draws)), samples=sum(map(len,draws)), new_native_denoises=0)


def source_case(state, packet, target, numerical, fold, archive, setup, roster, grids):
    combo, short = setup
    edges, rows = training_inputs(state, fold, archive, packet, target, numerical, combo, short)
    fields = source_fields(state, edges, packet, numerical, rows, roster[roster.fold.eq(fold)])
    info = rows.merge(grids,on=["file","medium"],how="left",sort=False,validate="many_to_one")
    assert info.input_sha256.tolist() == rows.input_sha256.tolist() and info.dx_m.notna().all()
    info = info.assign(actual_dt_s=info.rate*.02)
    x,b,h,e,_ = fields
    audit_observations(x, x.new_tensor(info.rate.to_numpy()), short)
    return build_reader(info, combo, x,b,h,e,edges,short), rows


def development_cases(panels, ref, fold, archive, setup, grids, source, raw):
    combo, short = setup
    cases = []
    for panel, packet, expert in panels:
        if panel.scope not in SCOPES:
            continue
        chosen = expert if panel.scope == SCOPES[0] else ref.replay(packet)[1]
        edges, points, rows = evaluation_inputs(panel, packet, fold, chosen, combo, archive, short)
        assert set(rows.input_sha256).isdisjoint(source.input_sha256)
        info = rows.merge(grids[panel.scope],on=KEYS,how="left",sort=False,validate="one_to_one",
                          suffixes=("","_grid"))
        assert info.input_sha256.tolist() == rows.input_sha256.tolist() and info.dx_m.notna().all()
        x = panel.data["x"]
        data = build_reader(info, combo, x, panel.data["refs"]["native"],
                            points["pure_history"], points["dipred_expert"], edges, short)
        records(raw, panel, fold, BASE, 0, SEED, data.anchor.cpu())
        cases.append((panel,data))
    return cases


def run(smoke):
    out = ROOT/("reader_smoke" if smoke else "reader_fit")
    out.mkdir(exist_ok=True)
    bank, archive = MatchedWindows(), HiddenArchive()
    grids, _, _ = geometry()
    old = DRIVEN/"42_240"
    registered = checked(old, "physical_leads.csv.gz")
    roster = checked(EDGE/"42","roster.csv.gz").query('split=="source"')
    axes = source_geometry(roster)
    baseline, ids = reference_receipts()
    combo = weights()
    plans = [verify(p) for p in (COVERAGE,BASIS,EXPERTS,AUX)]
    paths = ("fit_reader.py","momentum_reader.py","READOUT_PROTOCOL.md","interaction.py")
    definition = out/"definition.json"
    identity = dict(code={p:sha_file(ROOT/p) for p in paths}, data=bank.provenance,
                    geometry=sha_file(SOURCE/"receipt.json"), archived=sha_file(RECORD/"receipt.json"),
                    diagnostic=sha_file(DIAGNOSIS/"receipt.json"), baseline=ids,
                    seed=SEED, arms=list(ARMS), smoke=smoke)
    write(definition, identity)
    score_rows, source_rows, draws, fits = [], [], [], {}
    checkpoints = () if smoke else STEPS
    for fold in range(1 if smoke else len(FOLDS)):
        state = Fold(fold,bank.fold(fold))
        packet,y,order,panels = batches(state,archive,fold,*plans[:3])
        ref = FrozenReference(fold,baseline)
        settings = combo, auxiliary(fold,plans[3])["forward"]
        numerical = ref.replay(packet)[1]
        source, meta = source_case(state,packet,y,numerical,fold,archive,settings,roster,axes)
        schedule = order[:8 if smoke else STEPS[-1]]
        draws.append(pd.DataFrame(schedule).stack().reset_index(name="slot").assign(fold=fold))
        held = [] if smoke else development_cases(panels,ref,fold,archive,settings,grids,meta,score_rows)
        for arm in ARMS:
            folder = out/str(fold)/arm
            fit(folder,source,y,schedule,held,arm,checkpoints,sha_file(definition))
            fits[f"{fold}/{arm}"] = sha_file(folder/"receipt.json")
            for step in checkpoints:
                ptr = folder/f"step{step}.pt"
                assert sha_file(ptr) == verify(folder)["products"][ptr.name]
                net = MomentumReader().cuda().eval()
                net.load_state_dict(torch.load(ptr,weights_only=True,map_location="cpu"))
                forecast,_ = predict(net,source,arm)
                source_rows.append(source_records(meta,forecast,y,source.anchor,arm,step))
                for panel,ready in held:
                    forecast,_ = predict(net,ready,arm)
                    records(score_rows,panel,fold,arm,step,SEED,forecast.cpu())
            print(f"Fold {fold}, {arm}: {len(schedule)} matched updates.",flush=True)
    pd.concat(draws,ignore_index=True).to_csv(out/"draws.csv.gz",index=False,compression=GZIP)
    if score_rows:
        raw = with_columns(pd.DataFrame(score_rows))
        anchor_parity(raw,registered,BASE,BASE)
        previous = ("native","simple_refit","pure_history","dipred_expert","matched_parallel")
        found = pd.concat((raw,registered[registered.arm.isin(previous)]),ignore_index=True)
        pairs = [(arm,b) for arm in ARMS for b in (BASE,*previous)]
        pairs.extend((ARMS[0],b) for b in ARMS[1:])
        table = fit_scores(found,pairs,STEPS)
        table.to_csv(out/"paired.csv",index=False)
        raw.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
        pd.concat(source_rows,ignore_index=True).to_csv(out/"source_mse.csv.gz",index=False,compression=GZIP)
        main = ARMS[0]
        print(table.query('view=="full" and rate==0 and metric=="mse" and arm==@main')[
            ["scope","checkpoint","arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))
    save_receipt(out,"receipt.json",definition=sha_file(definition),fits=fits,
                 observed_prefix_verified=True,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke",action="store_true")
    arguments = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(arguments.smoke)
