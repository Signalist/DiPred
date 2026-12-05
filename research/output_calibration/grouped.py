"""Leave each geometry out of both precision training and checkpoint selection."""
from .fit import *


def subset(pair,mask):
    m,a=pair
    return m[mask].reset_index(drop=True),{k:v[mask] for k,v in a.items()}


def run():
    tr=read(TRAIN);va=read(VALID);rows=[]
    for held,training in [('selection','fit'),('confirm_cylinder','expanded_cylinder'),('confirm_controlled_cylinder','expanded_controlled_cylinder')]:
        trainset=subset(tr,tr[0].cohort.ne(training));valset=subset(va,va[0].cohort.ne(held))
        testset=subset(va,va[0].cohort.eq(held));m,a=testset
        for s in SEEDS:
            dest=OUT/'held-priors'/held;diag=train(s,trainset,valset,dest);one,b=subset(testset,m.seed.eq(s))
            z=states(one,b,np.array(diag));ms=predict(one,b,z)
            q=one.assign(risk=ms,linear=b['mse_linear'],map=b['mse_map'])
            rows.append(q.assign(excluded_train=training,selected_epoch=w.read_json(dest/('prior-'+str(s)+'.json'))['selected']))
    pd.concat(rows).to_csv(OUT/'held-geometry-prior.csv.gz',index=False)


if __name__=='__main__':run()
