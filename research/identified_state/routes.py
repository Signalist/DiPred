"""Recheck the earlier 20-to-200 block and frame issue routes directly against physical observations."""
import hashlib
from research.horizon_scale.data import CACHE as PRIOR_CACHE,OUT as PRIOR_OUT
from research.feedback_components.analyze import compare
from .core import *


def main():
    result=[];sources={};n=0
    for suite,arm,label in [('open','direct','block-open'),('closed','direct-issued','block-feedback'),
                            ('frame','open','frame-open'),('frame','closed','frame-feedback')]:
        relative=Path(suite)/'assessment'/'200'/arm
        for seed in SEEDS:
            root=PRIOR_OUT/relative;m=pd.read_csv(root/(str(seed)+'.csv.gz'))
            raw=np.memmap(PRIOR_CACHE/'issued'/relative/(str(seed)+'.f32'),mode='r',dtype='f4').reshape(len(m),10,2,20,32,64)
            with np.load(root/(str(seed)+'.npz')) as f:published=f['v']
            for row in m.itertuples():
                if row.file not in sources:sources[row.file]=torch.load(PRIOR_CACHE/(row.file+'.pt'),map_location='cpu')
                x,b=sources[row.file];k=row.start//20;truth=x[k+1:k+11].numpy()
                z=raw[row.Index];ref=b[k][:10].numpy()
                assert hashlib.sha256(z).hexdigest()==row.issued and hashlib.sha256(ref).hexdigest()==row.b
                def error(v):return np.square(truth.astype('f8')-v).mean(axis=(-1,-2)).transpose(1,0,2).reshape(2,200)
                loss=error(z);base=error(ref)
                np.testing.assert_allclose(published[row.Index,...,1],loss,atol=1e-13,rtol=1e-9)
                np.testing.assert_allclose(published[row.Index,...,0],base,atol=1e-13,rtol=1e-9)
                result.append(dict(arm=label,seed=seed,file=row.file,start=row.start,mse=loss.mean(),native=base.mean()))
                n+=1
    q=pd.DataFrame(result);q.to_csv(OUT/'historical-routes.csv.gz',index=False)
    wide=q.pivot_table(index='file',columns='arm',values='mse');wide['Native']=q.groupby('file').native.mean()
    pairs=[(a,'Native') for a in wide if a!='Native']+[('block-feedback','block-open'),('frame-feedback','frame-open')]
    pd.DataFrame(compare(wide,pairs,dict(physical_fields_checked=n))).to_csv(OUT/'historical-routes-paired.csv',index=False)
    print(n,'archived fields, all 200 leads',flush=True)


if __name__=='__main__':main()
