"""Bundle selected weights and one predesignated real issue for transport."""
import tarfile
import numpy as np
from .data import CFG,OUT,rows,load,digest,save_json
from .model import ARMS
from .audit import fields


def main():
    with tarfile.open(OUT/"models.tar.gz","w:gz") as archive:
        for seed in CFG["seeds"]:
            for arm in ARMS:
                p=OUT/str(seed)/(arm+".pt")
                archive.add(p,arcname=str(p.relative_to(OUT)))
    row=rows("assessment")[0]
    x,b=load(row)
    z=fields("assessment","DY-M1A1",42,row)[1]
    path=OUT/"issued-example.npz"
    np.savez_compressed(path,file_name=row["file"],round=2,previous_base=b[0].numpy(),
                        previous_residual=(x[1]-b[0]).numpy(),h=x[1].numpy(),b=b[1].numpy(),c=z[0],issued=z[1],revealed=x[2].numpy())
    save_json(OUT/"package.json",dict(checkpoints=len(ARMS)*len(CFG["seeds"]),archive=digest(OUT/"models.tar.gz"),sample=digest(path)))


if __name__=="__main__":
    main()
