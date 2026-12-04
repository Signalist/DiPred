"""Archive one complete 20-to-200 issuance for direct field inspection."""
import numpy as np
import pandas as pd
import torch
from .data import OUT, CACHE, array_hash, save_json, digest


def run():
    l=200
    arms=[('open','direct'),('closed','direct-issued'),('frame','open'),('frame','closed')]
    fields={}
    source={}
    for suite,arm in arms:
        path=OUT/suite/'assessment'/str(l)/arm/'42.csv.gz'
        t=pd.read_csv(path);row=t.iloc[0];k=row.start//20
        x,b=torch.load(CACHE/(row.file+'.pt'))
        base=b[k][:10]
        z=np.memmap(CACHE/'issued'/suite/'assessment'/str(l)/arm/'42.f32',dtype='f4',mode='r',
                    shape=(len(t),10,2,20,32,64))[0]
        assert array_hash(base)==row.b and array_hash(torch.from_numpy(z.copy()))==row.issued
        key=suite+'_'+arm.replace('-','_')
        fields[key]=z.transpose(1,0,2,3,4).reshape(2,l,32,64)
        source[key]=row.issued
    fields.update(H=x[k].numpy(), B=base.transpose(0,1).reshape(2,l,32,64).numpy(),
                  Y=x[k+1:k+11].transpose(0,1).reshape(2,l,32,64).numpy())
    p=OUT/'example-200.npz';np.savez_compressed(p,**fields)
    save_json(OUT/'example-200.json',dict(file=row.file,start=int(row.start),seed=42,
              physical_layout='channel,time,height,width',issued_hash_layout='block,channel,frame,height,width',
              field_sha=source,b=row.b,archive_sha=digest(p)))


if __name__=='__main__':run()
