"""Shifted normalized residual correlations on actual frozen SimpleRes histories."""
import csv
from collections import defaultdict

import numpy as np
import torch
from torch.nn.functional import normalize

from .cl_model import overlap
from .cl_source import CACHE

REGIONS = {"full": (0,32,0,64), "upstream": (0,32,0,32), "downstream": (0,32,32,64)}
KINDS = ("backbone_residual","simpleres_residual","simpleres_dynamic")
SHIFTS = tuple((dy,dx) for dy in range(-2,3) for dx in range(-6,7))
FIELDS = ["split","geometry","trajectory_id","reynolds_number","channel","residual_kind","region",
          "window_relation","matrix_row","matrix_col","time_lag","shift_x","shift_y","metric","value","sample_count"]


def correlation(a,b,dy,dx):
    u = overlap(a,dy,dx,False).flatten(-2)
    v = overlap(b,dy,dx,True).flatten(-2)
    u = normalize(u-u.mean(-1,keepdim=True),dim=-1)
    v = normalize(v-v.mean(-1,keepdim=True),dim=-1)
    return u @ v.transpose(-2,-1)


def all_shifts(fields):
    # First average issued window pairs per episode and preserve the 20×20 lead matrix.
    ras = []
    for dy,dx in SHIFTS:
        within = correlation(fields,fields,dy,dx).mean(1)
        adjacent = correlation(fields[:,:-1],fields[:,1:],dy,dx).mean(1)
        ras.append(torch.stack((within,adjacent),dim=1))
    return torch.stack(ras,dim=-1)


def emit(writer,data,role,geometry="airfoil"):
    # The source file, rather than each overlapping origin, is the statistical unit.
    files=defaultdict(list)
    for i,m in enumerate(data["meta"]):
        files[m["file"]].append(i)
    groups=defaultdict(list)
    for q,file in enumerate(files):
        groups[int(file.split("_",1)[0])].append(q)
    for (region,(y0,y1,x0,x1)) in REGIONS.items():
        for k in range(3):
            samples=[]
            for indices in files.values():
                yy,bb,ss=[data[key][indices,:,:,:,y0:y1,x0:x1].cuda() for key in ("target","backbone","simple")]
                real=yy-(bb if k==0 else ss)
                if k==2:
                    real=real-real.mean(3,keepdim=True)
                samples.append(all_shifts(real).mean(0).cpu().numpy())
            for group,indices in groups.items():
                m = np.stack([samples[i] for i in indices]).mean(0)
                for rel,name in enumerate(("within","adjacent")):
                    for c,channel in enumerate(("u","v")):
                        for i,j in np.ndindex(20,20):
                            dt=j-i+20*rel
                            a=m[rel,c,i,j]
                            # Negative displacements represent upstream movement in array coordinates.
                            common=[role,geometry,"",group,channel,KINDS[k],region,name,i+1,j+1,dt]
                            for v,(dy,dx) in zip(a,SHIFTS):
                                writer.writerow([*common,dx,dy,"joint_correlation",float(v),len(indices)])
                            best=int(np.argmax(a))
                            zero=SHIFTS.index((0,0))
                            for name_,value in (("fixed_location",a[zero]),("best_shift",a[best])):
                                dy,dx=SHIFTS[best] if name_=="best_shift" else (0,0)
                                writer.writerow([*common,dx,dy,name_,float(value),len(indices)])
        print(role,geometry,region,len(files),flush=True)


def main():
    root=CACHE/"spacetime"
    root.mkdir(parents=True,exist_ok=True)
    path=root/"correlation.csv"
    partial=path.with_suffix(".partial")
    if path.exists():
        return
    with partial.open("w",newline="") as dest:
        writer=csv.writer(dest)
        writer.writerow(FIELDS)
        for role in ("fit","calibration"):
            data=torch.load(CACHE/f"shared-{role}-B-42.pt",map_location="cpu")
            emit(writer,data,role)
            del data
    partial.replace(path)
    print("Complete correlation rows",path.stat().st_size,flush=True)




def lag_spectrum(fields):
    # Convert [origin, window, channel, lead, y, x] to one chronological axis.
    u = fields.transpose(1,2).flatten(2,3)
    n = u.shape[2]
    i,j = torch.triu_indices(n,n,device=u.device)
    lag=j-i
    counts=torch.bincount(lag,minlength=n)
    index=lag.view(1,1,-1).expand(len(u),u.shape[1],-1)
    def shifted(dy,dx):
        pair=correlation(u,u,dy,dx)[...,i,j]
        sums=pair.new_zeros(len(u),u.shape[1],n)
        sums.scatter_add_(2,index,pair)
        return (sums/counts).mean(0)
    return torch.stack([shifted(dy,dx) for dy,dx in SHIFTS],dim=-1).cpu().numpy()


def extended_lags():
    out=CACHE/"spacetime"/"long-lag.csv"
    partial=out.with_suffix(".partial")
    if out.exists():
        return
    roles={r:torch.load(CACHE/f"shared-{r}-B-42.pt",map_location="cpu") for r in ("fit","calibration")}
    with partial.open("w",newline="") as dest:
        writer=csv.writer(dest)
        writer.writerow(FIELDS)
        for region,(y0,y1,x0,x1) in REGIONS.items():
            for kind in range(3):
                reference=None
                for split,data in roles.items():
                    files=defaultdict(list)
                    groups=defaultdict(list)
                    for i,m in enumerate(data["meta"]):
                        files[m["file"]].append(i)
                    per_file={}
                    for file,indices in files.items():
                        yy,bb,ss=[data[key][indices,:,:,:,y0:y1,x0:x1].cuda() for key in ("target","backbone","simple")]
                        e=yy-(bb if kind==0 else ss)
                        if kind==2:
                            e=e-e.mean(3,keepdim=True)
                        per_file[file]=lag_spectrum(e)
                        groups[int(file.split("_",1)[0])].append(file)
                    if split=="fit":
                        reference=np.mean(list(per_file.values()),axis=0).argmax(-1)
                    for re,fs in groups.items():
                        values=np.mean([per_file[f] for f in fs],axis=0)
                        for ch,c in enumerate(("u","v")):
                            for lag,a in enumerate(values[ch]):
                                common=[split,"airfoil","",re,c,KINDS[kind],region,"all_windows","","",lag]
                                for val,(dy,dx) in zip(a,SHIFTS):
                                    writer.writerow([*common,dx,dy,"joint_lag_correlation",float(val),len(fs)])
                                d={"fixed_lag":SHIFTS.index((0,0)),"best_lag":int(a.argmax()),
                                   "fit_selected_lag":int(reference[ch,lag])}
                                for metric,i in d.items():
                                    dy,dx=SHIFTS[i]
                                    writer.writerow([*common,dx,dy,metric,float(a[i]),len(fs)])
                print("all leads",region,KINDS[kind],flush=True)
    partial.replace(out)
    print("Complete lag table",out.stat().st_size,flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--long-lag",action="store_true")
    opts=parser.parse_args()
    if opts.long_lag:
        extended_lags()
    else:
        main()
