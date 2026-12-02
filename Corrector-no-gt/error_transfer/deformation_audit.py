"""Check the chronology screen against a field with known time-varying pixel displacement."""
import json

import torch

from reliability.backbone import configure
from .data import ROOT
from .deformation_continuity import measure, render


def known_motion():
    configure()
    y,x=torch.meshgrid(torch.linspace(0,1,32,device="cuda"),
                       torch.linspace(0,1,64,device="cuda"),indexing="ij")
    age=torch.linspace(0,.25,20,device="cuda")[:,None,None]
    base=torch.stack((torch.sin(11*x+1.2*y+age),torch.cos(8*y+x-1.1*age)),0)[None]
    state=torch.zeros(1,2,2,4,8,device="cuda")
    state[:,0,0],state[:,1,0]=.16,-.15
    state[:,0,1],state[:,1,1]=.38,.18
    truth,_=render(base,state,"warp_trend",1.5)
    out={a:measure(base,truth,a,0,1.5) for a in ("warp_trend","warp_shared","add_trend")}
    assert all(v["fit_mse"][0]<v["fit_base"][0] for v in out.values())
    assert out["warp_trend"]["mse"][0]<.25*out["warp_shared"]["mse"][0]
    return out


if __name__=="__main__":
    results=known_motion()
    (ROOT/"results"/"deformation_continuity_known_motion.json").write_text(json.dumps(results,indent=2)+"\n")
