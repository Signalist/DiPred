"""Counterfactual replay uses past labels only; verify input equivalence, backbone and gradient adaptations."""
import numpy as np
import torch
from .common import *
from .score import History
from .online import Online
from .train import restore
from .model import correction


def run():
    src=stream('selection');(h,b,y),ids,_,t=src
    results=[];lock=w.read_json(OUT/'freeze.json')
    for s in SEEDS:
        c0=w.old_model('direct0',s);net=chosen('map',s)
        def cases(change):
            hist=History();online=Online(s,'both',*lock['choices']['both'])
            emitted=[];adaptive=[];future=[]
            for k in range(2):
                args=hist.begin(h[k:k+1],b[k:k+1],float(t[k]))
                with torch.no_grad():
                    base=b[k:k+1]+w.old_delta(c0,*args[:2])
                    z=base+predict_increment(net,*args);emitted.append(z)
                    adaptive.append(online.issue(args,base))
                truth=y[k:k+1].clone()
                if k==0 and change:truth[:,:-1]+=.02
                online.reveal(truth);hist.reveal(truth)
                future.append(float(truth.sum()))
            return emitted,adaptive
        a,x=cases(False);b0,z=cases(True)
        assert torch.equal(a[0],b0[0]) and torch.equal(x[0],z[0])
        map_change=float((a[1]-b0[1]).abs().max());online_change=float((x[1]-z[1]).abs().max())
        assert map_change>0 and online_change>0
        hist=History();hist.begin(h[:1],b[:1],float(t[0]));hist.reveal(y[:1])
        args=hist.begin(h[1:2],b[1:2],float(t[1]));hh,bb,mb,mr,v,clock=args
        torch.testing.assert_close(mean(mb.double())+mean(mr.double()),mean(y[:1].double()),atol=2e-8,rtol=2e-7)
        with torch.no_grad():
            rec=(mean(y[:1].double())-mean(mb.double())).float()
            recovered=predict_increment(net,hh,bb,mb,rec.expand_as(mr),v,clock)
            own=predict_increment(net,*args)
            rec_rms=float((recovered-own).double().square().mean().sqrt())
            map_repr_diff=float((rec-mean(mr)).abs().max())
            assert map_repr_diff<1e-6
            centered={}
            for arm in ('Dmean','Dfull'):
                d=correction(restore(arm,s),args)
                centered[arm]=float(mean(d.double()).abs().max())
                assert centered[arm]<1e-8
            q=correction(restore('constant',s),args)
            assert torch.equal(q,q[:,:1,:,:1].expand_as(q))
            # Keep current H and true past fixed. Perturb current B in its second half.
            changed=bb.clone();changed[:,5:]+=.005
            alt=hh,changed,mb,mr,v,clock
            za=changed+w.old_delta(c0,hh,changed)+predict_increment(net,*alt)
            sensitivity=float((za-a[1]).square().mean().sqrt())
            assert sensitivity>1e-4
        results.append(dict(seed=s,withheld_change_at_issue=0,later_map_change=map_change,later_online_change=online_change,
                       backbone_suffix_perturbation_rms=sensitivity,source_mean_identity=True,recovered_map_max=map_repr_diff,recovered_increment_rms=rec_rms,
                       dynamic_max_time_mean=centered,constant_exact=True))
    w.save_json(OUT/'causal.json',results)


if __name__=='__main__':w.setup();run()
