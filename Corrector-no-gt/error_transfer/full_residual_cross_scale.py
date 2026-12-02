"""Test whether time-ordered cross-scale velocity products predict a signed residual."""
import json
import torch
import torch.nn.functional as F
from .data import ROOT
from .full_residual_ordered_bands import band_grams, center, collect, increments, summarize, train_and_test
from wake_audit.evaluate import configure


def smooth(q):
    n,c,t,ny,nx = q.shape
    f = q.flatten(1,2)
    return F.avg_pool2d(F.pad(f,(2,2,2,2),mode="replicate"),5,stride=1).reshape(n,c,t,ny,nx)


def stress_divergence(carrier, detail):
    # Independent streamwise and transverse signed flux gradients. The row
    # coordinate increases downward, with opposite sign to physical v.
    xx = carrier[:,:1]*detail
    yx = -carrier[:,1:]*detail
    n,c,t,ny,nx = xx.shape
    x = F.pad(xx.flatten(1,2),(1,1,0,0),mode="replicate").reshape(n,c,t,ny,nx+2)
    y = F.pad(yx.flatten(1,2),(0,0,1,1),mode="replicate").reshape(n,c,t,ny+2,nx)
    return .5*torch.cat([x[...,2:]-x[...,:-2],y[...,2:,:]-y[...,:-2,:]],1)


def signed_products(b, history, scale):
    # The preceding published window is an input to the actual DiPred call.
    # Both fields here are centered within their own issued windows.
    native = torch.cat((center(history),center(b)),2)
    coarse = smooth(native)
    detail = native-coarse
    now = torch.arange(20,40,device=b.device)
    even, odd = [], []
    for gap in (1,4):
        left = now-gap
        right = (now+gap).clamp_max(39)
        forward = stress_divergence(coarse.index_select(2,left),detail.index_select(2,right))
        backward = stress_divergence(coarse.index_select(2,right),detail.index_select(2,left))
        even.append(.5*(forward+backward))
        odd.append(.5*(forward-backward))
    return center(torch.cat(even,1)/scale), center(torch.cat(odd,1)/scale)


def grams(prefix, history, native, issued, truth):
    scale = center(prefix).square().mean((1,2,3,4),keepdim=True).clamp_min(.005**2).sqrt()
    even,odd = signed_products(native,history,scale)
    fields = torch.cat((center(issued),center(native),increments(native),even,odd,odd.flip(2),center(truth-issued)),1)
    return band_grams(fields,truth-issued)


if __name__ == "__main__":
    configure("cuda")
    rows, matrices = collect(grams)
    common = list(range(24))
    arms = dict(linear=list(range(16)), symmetric=common, ordered=common+list(range(24,32)),
                reverse=common+list(range(32,40)))
    results, fitted = train_and_test(rows, matrices, arms)
    results.to_csv(ROOT/"results/full_residual_cross_scale_source.csv.gz",index=False)
    (ROOT/"weights/full_residual_cross_scale.json").write_text(json.dumps(fitted,separators=(",",":"))+"\n")
    summary = summarize(results)
    summary.to_csv(ROOT/"results/full_residual_cross_scale_summary.csv",index=False)
    print(summary.query('condition=="equal_Re" and band=="all"').pivot_table(
        index=["seed","t"],columns="arm",values="gain_pct").to_string(),flush=True)
