"""Validate native sampling, physical residual state, gradient paths and inference cost."""
import argparse
import json

import pandas as pd
import torch

from flow import Native
from .data import ROOT, Episodes
from .direction_trust import gain, oracle
from .direction_trust_data import observe as trust_inputs
from .direction_trust_score import load_policy as trust_load, step as trust_step
from .residual_change_data import segments, expand
from .segment_propagation import release
from .segment_propagation_score import load_policy, prefix_release
from .simple_res_correspondence_score import load
from .simple_res_dynamics import issue

RESULTS = ROOT / "results"


def check(native, ds, seed):
    group, _ = load_policy(native, "segment", "ordered", seed, 16)
    net, = group
    x = ds.load(ds.cases(200, "dev")[:1], 40)
    prefix = x[:, :, :20].contiguous()
    calls = []
    def count(_, args):
        if len(calls) % 4 == 0:
            assert args[0].count_nonzero() == 0
        calls.append(int(args[1][0]))
    hook = native.net.net.register_forward_pre_hook(count)
    try:
        h, state, (p, _, _, corr) = release(net, native, prefix, None, "ordered")
        v, _, (p2, _, gate, c2) = release(net, native, h, state, "ordered")
        assert torch.equal(h, p+corr) and torch.equal(v, p2+c2)
        assert torch.equal(state[0], p[:, :, -5:]) and torch.equal(state[1], corr[:, :, -5:])
        loss = (v-x[:, :, 40:60]).square().mean()
        g1, gm = torch.autograd.grad(loss, (h, state[1]))
        assert min(g1.norm(), gm.norm()) > 0
    finally:
        hook.remove()
    assert calls == [99, 66, 33, 0]*2
    assert all(not p.requires_grad for p in native.net.parameters())
    with torch.inference_mode():
        pool, _ = load("long_pool_fixed", seed, native)
        first, prev, first_msg, _ = trust_inputs(pool, native, prefix, None)
        q, _, msg, _ = trust_inputs(pool, native, first, prev)
        baseline, _ = issue(pool, native, first, "simple")
        assert torch.equal(q, baseline) and first_msg.count_nonzero() == 0
        y = x[:, :, 40:60]
        energy, dot = segments(msg.square()), segments(msg*(y-q))
        sq = lambda z: z.double().square().mean()
        signed, positive = (oracle(energy, dot, k) for k in (-1., 0.))
        manual = sq(q-y)-sq(q+(expand(signed)-1)*msg-y)
        analytic = gain(signed, energy, dot).double().mean()
        assert torch.isclose(analytic, manual, rtol=5e-4, atol=5e-12)
        assert gain(signed,energy,dot).mean() >= gain(positive,energy,dot).mean()-1e-12
    result = dict(seed=seed, calls=calls, state_matches_last_five=True, frozen_backbone=True,
        second_window_to_history_grad_norm=float(g1.norm()), second_window_to_state_grad_norm=float(gm.norm()),
        second_window_mean_abs_gate=float(gate.detach().abs().mean()),
        logical_state_bytes=sum(a.numel()*a.element_size() for a in state),
        state_storage_bytes=sum(a.storage().size()*a.element_size() for a in state),
        true_sign_gain=float(manual), formula_gain=float(analytic), first_sign_message_zero=True,
        unchanged_sign_identical_to_pool_same_history=True)
    (RESULTS/f"segment_propagation_audit_{seed}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


@torch.inference_mode()
def costs(native, ds):
    seed=42
    simple, _=load("long_simple",seed,native)
    pool, _=load("long_pool_fixed",seed,native)
    seg, _=load_policy(native,"segment","ordered",seed,16)
    prefix, _=load_policy(native,"prefix","signed",seed,16)
    frozen, readout, _=trust_load("frozen","signed",seed,native)
    joint, _, _=trust_load("joint","signed",seed,native)
    init=ds.load(ds.cases(200,"dev")[:1],0).contiguous()
    nets=dict(simple=(simple,), pool=(pool,), segment=seg, prefix=prefix,
              direction_frozen=(frozen,readout), direction_joint=(joint,))
    def run(arm):
        h=init
        state=None
        for i in range(10):
            if arm in ("simple","pool"):
                h,_=issue(nets[arm][0],native,h,"simple")
            elif arm=="segment":
                h,state,_=release(seg[0],native,h,state,"ordered")
            elif arm=="prefix":
                h,state=prefix_release(prefix,native,h,state,i,"signed")
            else:
                head, auxiliary=(frozen,readout) if arm=="direction_frozen" else (joint,None)
                h,state,_=trust_step(head,auxiliary,native,h,state,"signed","trained")
        return h
    arms=list(nets)
    for arm in arms:
        for _ in range(3):run(arm)
    rows=[]
    for rep in range(15):
        i=rep%len(arms)
        for arm in arms[i:]+arms[:i]:
            torch.cuda.synchronize()
            baseline=torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            final=run(arm)
            end.record()
            end.synchronize()
            params=[p for net in nets[arm] for p in net.parameters()]
            rows.append(dict(arm=arm,repeat=rep,h200_ms=start.elapsed_time(end),
                             extra_peak_bytes=torch.cuda.max_memory_allocated()-baseline,
                             params=sum(p.numel() for p in params),weight_bytes=sum(p.numel()*p.element_size() for p in params)))
            del final
    table=pd.DataFrame(rows)
    table.to_csv(RESULTS/"segment_propagation_runtime.csv",index=False)
    print(table.groupby("arm").median().to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=["audit","cost"])
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    a=p.parse_args()
    base,dev=Native(),Episodes("dipred","dev")
    if a.task=="cost":costs(base,dev)
    else:
        for seed in a.seeds:check(base,dev,seed)
