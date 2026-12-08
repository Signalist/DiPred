"""Windowwise temporal Gram matrices, energy spectra and conditional transfer probes."""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from reliability.backbone import configure
from .data import OUT, correction, panel, simple


def gram(z):
    f = z.transpose(1, 2).flatten(2)
    cov = f @ f.transpose(1, 2) / f.shape[-1]
    scale = cov.diagonal(dim1=1, dim2=2).clamp_min(1e-30).sqrt()
    corr = cov / (scale[:, :, None] * scale[:, None, :])
    eigs = torch.linalg.eigvalsh(cov).flip(1).clamp_min(0)
    return corr, eigs / eigs.sum(1, keepdim=True).clamp_min(1e-30)


@torch.no_grad()
def diagnostics(role="validation"):
    suffix = "" if role=="validation" else "-"+role
    h, b, y, meta = panel(role)
    d = torch.cat([correction(simple_model, x, p) for x, p in zip(h.split(8), b.split(8))])
    matrices, spectrum, ranks, frame = [], [], [], []
    frequencies = torch.meshgrid(torch.fft.fftfreq(32, device="cuda"), torch.fft.rfftfreq(64, device="cuda"), indexing="ij")
    radius = (frequencies[0]**2 + frequencies[1]**2).sqrt()
    mask = radius < .125
    for name, z in dict(residual=y-b, predicted=d, remaining=y-(b+d)).items():
        spec = torch.fft.rfft2(z)
        low = torch.fft.irfft2(spec * mask, s=z.shape[-2:])
        for region, part in dict(full=z, dynamic=z-z.mean(2, keepdim=True), low=low, high=z-low,
                                 upstream=z[..., :32], downstream=z[..., 32:]).items():
            corr, eig = gram(part)
            for f in sorted({r["file"] for r in meta}):
                ids = [i for i, r in enumerate(meta) if r["file"] == f]
                m = corr[ids].mean(0).cpu().numpy()
                iy, ix = np.indices((20, 20))
                matrices.append(pd.DataFrame(dict(signal=name, view=region, file=f, lead=iy.ravel()+1,
                                                  other=ix.ravel()+1, cosine=m.ravel())))
                e = eig[ids].mean(0).cpu().numpy()
                ranks.append(pd.DataFrame(dict(signal=name, view=region, file=f, mode=np.arange(1,21), energy=e)))
                if region in ("full", "low", "high", "dynamic", "downstream", "upstream"):
                    power = part[ids].square().mean((0, 1, 3, 4)).cpu().numpy()
                    frame.append(pd.DataFrame(dict(file=f, signal=name, view=region, lead=np.arange(1,21), mse=power)))
        # Multiplicity of the omitted conjugate bins of the real FFT.
        weights = z.new_ones(33); weights[1:-1] = 2
        for j in range(12):
            energy = (spec.abs().square() * weights * ((radius >= j/16) & (radius < (j+1)/16))).sum((-2,-1)) / (32*64)**2
            for f in sorted({r["file"] for r in meta}):
                ids = [i for i,r in enumerate(meta) if r["file"] == f]
                spectrum.append(dict(signal=name,file=f,radial_bin=j,power=float(energy[ids].mean())))
    for rows, name in [(matrices,"cosine"), (ranks,"eigenspectrum"), (frame,"diagnostic-leads")]:
        pd.concat(rows).to_csv(OUT/(name+suffix+".csv.gz"), index=False)
    pd.DataFrame(spectrum).to_csv(OUT/("spatial-spectrum"+suffix+".csv"), index=False)


def features(h, b, d, e, lag, kind):
    # Local per-pixel probes, common target support for all lags.
    t = torch.arange(6, 20, device=b.device)
    anchor = h[:, :, -1:]
    common = [b[:, :, t] - anchor, d[:, :, t], (anchor-h.mean(2,keepdim=True)).expand(-1,-1,len(t),-1,-1)]
    if kind == "other_prediction":
        common += [b[:, :, t-lag]-anchor, d[:, :, t-lag]]
    if kind.startswith("oracle"):
        prev = e[:, :, t-lag]
        common += [prev if kind == "oracle" else prev.roll(1,0)]
    x = torch.cat(common, 1).movedim(1,-1).reshape(-1, sum(v.shape[1] for v in common)).double() / .02
    return F.pad(x, (0,1), value=1.), e[:, :, t].movedim(1,-1).reshape(-1,2).double() / .02


@torch.no_grad()
def probes():
    acc, rows = {}, []
    for role in ("fit", "validation", "calibration"):
        h, b, y, meta = panel(role)
        # Equal number of distributed windows per source. Use eight per file for inexpensive fits.
        ids = [i for i in range(len(meta)) if i % (29 if role=="fit" else 12) in (0,2,4,6,8,10,11)]
        for start in range(0,len(ids),8):
            idx = ids[start:start+8]
            x,p,g = h[idx],b[idx],y[idx]
            d = correction(simple_model, x,p)
            e = g-(p+d)
            for lag in (1,3,6):
                for kind in ("local","other_prediction","oracle","oracle_swapped"):
                    a,u = features(x,p,d,e,lag,kind)
                    key = (lag,kind)
                    if role=="fit":
                        if key not in acc:
                            acc[key]=[a.T@a, a.T@u]
                        else:
                            acc[key][0].addmm_(a.T,a); acc[key][1].addmm_(a.T,u)
                    else:
                        coef = torch.linalg.solve(acc[key][0],acc[key][1])
                        mse = ((a@coef-u)*.02).square().reshape(len(idx),-1).mean(1)
                        for i,val in zip(idx,mse.tolist()):
                            rows.append(dict(role=role,file=meta[i]["file"],start=meta[i]["start"],lag=lag,
                                             kind=kind,mse=val))
    pd.DataFrame(rows).to_csv(OUT/"conditional-probes.csv.gz",index=False)


if __name__ == "__main__":
    import sys
    configure()
    simple_model = simple(42)
    if "geometry" in sys.argv: diagnostics()
    if "geometry-calibration" in sys.argv: diagnostics("calibration")
    if "probe" in sys.argv: probes()
