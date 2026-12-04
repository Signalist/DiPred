"""Recreate only the locked reference fields on a fresh checkout without changing historical results."""
from contextlib import ExitStack
import h5py
import numpy as np
import pandas as pd
import torch
from .common import PRIMARY,OUT,WORK,PRIOR,RAW,SEEDS,previous,configure,digest,field,fingerprint,layout,rows,predictor,loadjson
from .evaluate import reference_labels
from research.cross_backbone_residual.evaluate import Stream,predict_group
from research.cross_backbone_residual.linear import LinearHead
from research.cross_backbone_residual.train import restore

def reference_models(back):
    base=reference_labels();models={}
    locked=loadjson(PRIOR/"lock.json")["weights"]
    for name,label in base.items():
        if name=="raw":continue
        kind,seed,tag=label.split("-")
        if name.startswith("old_"):
            path=PRIOR/"weights"/f"{back}-{label}.pt"
            assert digest(path)==locked[path.name];model=restore(path)
        else:model=LinearHead(previous(back,kind,tag)).cuda().eval()
        models[label]=(model,int(seed))
    return models

@torch.inference_mode()
def run(back,role):
    base=reference_labels();models=reference_models(back)
    net=predictor(back);files=rows(role)
    dest=WORK/"references"/role/back;dest.mkdir(parents=True,exist_ok=True)
    rec=pd.read_csv(PRIOR/f"issues-{role}-{back}.csv.gz").set_index(["file","window"])
    for off in range(0,len(files),6):
        group=files[off:off+6];start,n=layout(role,group[0])
        with ExitStack() as ctx:
            sources=[ctx.enter_context(h5py.File(RAW/r["file"])) for r in group]
            streams=[Stream(field(src,start)[None].cuda(),r["file"],net,models) for r,src in zip(group,sources)]
            arrays=[np.lib.format.open_memmap(dest/(r["file"]+".tmp"),mode="w+",dtype="float32",
                      shape=(n,len(base),2,20,32,64)) for r in group]
            for j in range(n):
                pred=predict_group(streams)
                for i,(st,archive) in enumerate(zip(streams,arrays)):
                    receipt=rec.loc[(st.file,j+1)]
                    assert fingerprint(st.h)==receipt.history and fingerprint(st.raw)==receipt.raw
                    archive[j]=torch.stack([pred[label][i] for label in base.values()]).cpu().numpy()
                    archive.flush()
                for st,src in zip(streams,sources):st.reveal(field(src,start+20*(j+1))[None].cuda())
            for r in group:(dest/(r["file"]+".tmp")).replace(dest/(r["file"]+".npy"))

if __name__=="__main__":
    configure()
    for b in PRIMARY:
        for role in ("dev","test"):run(b,role)
