"""Preselection mechanisms on a fixed one-file-per-domain development panel."""
from .bfit import *
def run():
    seed=42;setup(seed);data=bank(seed,'dev');model=Estimator(seed);ix=[]
    for d in DOMAINS:
        name=next(r['file'] for r in rows('dev') if r['domain']==d)
        ix.extend(i for i,r in enumerate(rows('dev')) if r['file']==name)
    g=data['g'][ix,...,:6,:6];q=data['q'][ix,...,:6];v=data['v'][ix]
    report={}
    for mode in ('frozen','last','cum','prefix','window','exact','prefix_half','prefix_two','repeat2','duplicate_exact','last_exact'):
        t=model.base;hist=[];errs=[];support=[]
        for k in range(9):
            errs.append(objective(g[:,k],q[:,k],v[:,k],t))
            if k<8:
                hist.append((g[:,k],q[:,k]));t=update_rule(mode,hist,model.base,t,model.prior)
                support.append(objective(g[:,k],q[:,k],v[:,k],t))
        field=torch.stack(errs,1).mean((1,2,3)).reshape(3,2).mean(1)*UNIT**2
        report[mode]=dict(domain=dict(zip(DOMAINS,field.tolist())),support=float(torch.stack(support).mean()*UNIT**2))
    eig=torch.linalg.eigvalsh(g.double());cond=eig[...,-1]/eig[...,0].clamp_min(1e-12)
    pos=cond.detach().cpu().numpy()
    for row in report.values():row['J']=np.mean([row['domain'][d]/report['cum']['domain'][d] for d in DOMAINS])
    save(RESULTS/'B-pilot.json',dict(seed=seed,files=sorted({rows('dev')[i]['file'] for i in ix}),methods=report,
         unregularized_condition_median=float(np.median(pos)),condition_p95=float(np.percentile(pos,95)),
         zero_min_fraction=float((eig[...,0]<1e-8).double().mean()),prior_min=float(torch.linalg.eigvalsh(model.prior.double()).min())))
if __name__=='__main__':run()
