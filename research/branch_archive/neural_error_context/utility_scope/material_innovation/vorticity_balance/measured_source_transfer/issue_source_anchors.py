"""Replay the published measured strong point on the admitted past-only windows."""

import inspect
from pathlib import Path

import pandas as pd
import torch

from acquire import CACHE, save
from acquire_poitiers import sha_file, write
from condition_issue import directions, native_defaults
from issue_centres import identity, means
from issue_history_response import EPS, PureHistory
from issue_measured_source import ISSUE
from kinematics_data import physical
from measured_replay import PIV, STRONG, observations
from ridge_data import FOLDS
from regime_data import HISTORY
from run_innovations import read_json
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "source_anchors.json"


@torch.no_grad()
def sides(x, rate, engine):
    step = EPS * directions(x, engine.path.helper)["aligned"]
    chain = []
    for data in (x + step, x - step):
        base = physical(engine.path.center(data)[0])
        strict = torch.stack([m(data, rate) for m in engine.path.strict]).mean(0)
        assert engine.path.center.issue.native is None and all(not m.source.spatial.engine.steps for m in engine.path.strict)
        chain.append((data, base, strict))
    return chain


@torch.no_grad()
def reference_batch(x, r, native, h, upstream, engines):
    shared = sides(x, r, engines[0])
    raw = (shared[0][1] - shared[1][1]) / (2 * EPS)
    result = []
    for net in engines:
        base = net.point(x, upstream, h, r)
        a,b = [net.point(batch, center, hist, r) for batch, center, hist in shared]
        normalized = (a-b)/(2*EPS)
        d = torch.stack((normalized, raw))
        native_gain, zero_gain = means((x, native, [{"rate": r}]*len(x)), base, h, upstream,
                                       d, net.fold, net.path.helper)
        result.append(torch.stack((base + native_gain, base + zero_gain), dim=1).cpu())
    return result


@torch.no_grad()
def parity(engines):
    panels, info = observations()
    packet = panels["measured_original"]
    key = PIV / "recenter" / "issue.json"
    meta = read_json(key)
    src = CACHE/meta["cache"]
    assert sha_file(src) == meta["tensor"] and meta["targets_read"] == 0
    expected = torch.load(src, map_location="cpu", weights_only=False)
    assert packet["rows"].to_dict("records") == expected["rows"]
    scores = []
    for cadence, q in packet["rows"].groupby("rate"):
        ids = q.index[:1].tolist()
        x = packet["x"][ids].cuda()
        b, h, u = (packet["refs"][name][ids].cuda() for name in ("native", HISTORY, "strong_state_history"))
        got = reference_batch(x, int(cadence), b, h, u, engines)
        for index, result in enumerate(got):
            other = expected["centres"][str(index)][ids]
            rms = (result-other).square().mean().sqrt().item()
            assert rms < 2e-4, (index,cadence,rms)
            scores.append(dict(fold=index, rate=int(cadence), file=q.iloc[0].file,
                               complete_anchor_rms_m_s=rms))
    path = ROOT/"anchor_parity.csv"
    pd.DataFrame(scores).to_csv(path,index=False)
    return dict(archives=info,replayed=sha_file(key)), path


@torch.no_grad()
def main():
    label = read_json(ISSUE)
    source = CACHE / label["cache"]
    assert label["cache_sha256"] == sha_file(source) and label["target_values_read"] == 0
    prior = dict(code=sha_file(__file__), issuance=sha_file(ISSUE), old_anchor=identity(), epsilon=EPS,
                 folds=[list(f) for f in FOLDS], definition=sha_file(inspect.getfile(PureHistory)),
                 native_checkpoints_used=0,target_values_read=0)
    if OUT.exists():
        state = read_json(OUT)
        assert state["identity"] == prior and sha_file(CACHE/state["anchor_cache"]) == state["anchor_sha256"]
        return
    configure()
    native_defaults()
    torch.set_num_threads(4)
    file = torch.load(source,map_location="cpu",weights_only=False)
    assert "y" not in file
    engines = [PureHistory(s) for s in range(len(FOLDS))]
    audit, proof = parity(engines)
    rows = pd.DataFrame(file["rows"])
    anchors = [torch.empty_like(file["x"]).unsqueeze(1).repeat(1,2,1,1,1,1) for _ in engines]
    with torch.no_grad():
        for rate,sub in rows.groupby("rate"):
            for offset in range(0,len(sub),2):
                present = sub.index.tolist()[offset:offset+2]
                x = file["x"][present].cuda()
                rates = int(rate)
                refs = tuple(file["refs"][k][present].cuda() for k in ("native", HISTORY, "strong_state_history"))
                for i,out in enumerate(reference_batch(x,rates,*refs,engines)):
                    anchors[i][present] = out
                print(rate,offset+len(present),"measured anchor windows computed",flush=True)
    assert all(a.isfinite().all() for a in anchors)
    assert all(m.path.native is None and m.path.center.issue.native is None for m in engines)
    path = CACHE / f"dipred-measured-training-anchor-{label['registration'][:20]}.pt"
    save(dict(rows=file["rows"],anchors=anchors),path)
    write(OUT,dict(identity=prior,anchor_cache=path.name,anchor_sha256=sha_file(path),audit=audit,
          new_native_denoises=0,new_confirmation_opened=0,products={proof.name:sha_file(proof)}))


if __name__ == "__main__":
    main()
