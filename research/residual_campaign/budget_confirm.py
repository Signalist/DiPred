"""Frozen optimizer-seed replication and one-pass reuse of the two old evaluation cohorts."""
import argparse
import json
import pandas as pd
from budget_lib import HERE, ROOT, WidthVelocity, restored, draw, torch
from budget_scores import Record,generator
from budget_summary import calc
from fit_state import device
from common import load
from law import Law

def freeze():
    q=pd.read_csv(HERE/'budget_query_summary.csv')
    c=q.query('model in ["correlated_32_full","correlated_48_full","correlated_72_full"] and step==4800 and nfe==4')
    assert len(c)==3
    model=c.sort_values('selection').iloc[0].model
    p=pd.read_csv(HERE/'budget_query_pairs.csv')
    g=q.query('model in ["joint_prior","correlated_prior","white_prior"] and step==0').sort_values('selection').iloc[0].model
    link=p.query('model==@model and reference==@g and subset=="selection" and step==4800').iloc[0]
    eligible=link.gain_pct>1 and link.lo>0
    width=int(model.split('_')[1]) if eligible else 48
    payload=dict(model=model,advance=bool(eligible),reference=g,step=4800,width=width,nfe=4,members=32,
                 source_gain=float(link.gain_pct),lo=float(link.lo),hi=float(link.hi),seeds=[42,43],
                 select='minimum source Q1–3 among full widths at 4800; no transfer or outer labels used',
                 compare='K32 matched priors and old analytic scalar; paired file intervals; no outer retuning')
    p=HERE/'budget_freeze.json'
    if p.exists() and json.loads(p.read_text())!=payload:
        raise RuntimeError('Frozen checkpoint identity changed')
    p.write_text(json.dumps(payload,indent=2)+'\n')
    print(width)

@torch.inference_mode()
def evaluate():
    info=json.loads((HERE/'budget_freeze.json').read_text())
    width=info['width']
    trained=WidthVelocity(width,'full').cuda().eval()
    ck=torch.load(HERE/f'budget_correlated_{width}_full_seed43_4800.pt',map_location='cuda')
    assert ck['step']==4800
    trained.load_state_dict(ck['weights'])
    primary=restored('correlated',width,'full',4800)
    amp=restored('correlated',48,'scale',4800)
    plain=restored('correlated',48,'null',4800)
    fields=[];queries=[]
    priors={tag:Law(law) for tag,law in [('correlated','separable'),('joint','joint')]}
    for role in ['source_selection','development','historical']:
        data=load(role)
        x,e=data['z'].cuda(),data['e'].cuda()
        out=Record()
        for j in range(0,len(x),2):
            sl=slice(j,j+2)
            z,y=x[sl],e[sl]
            meta=[dict(role=role,**r) for r in data['rows'][sl]]
            s=priors['correlated'].scale(z)
            pri={a:law.sample(s,32,generator(15004+j)) for a,law in priors.items()}
            for arm,vals in pri.items():
                out.add(meta,arm+'_prior',0,0,vals,y,0.)
            for nm,net in [(f'full{width}_42',primary),(f'full{width}_43',trained),('scale48_42',amp),('null48_42',plain)]:
                fieldsample=draw(net,z,s,pri['correlated'],4)
                out.add(meta,nm,4800,4,fieldsample,y,0.)
        q=pd.DataFrame(out.queries)
        scalar=pd.read_csv(ROOT/f'base_{role}_queries.csv.gz').query('arm=="scalar_empirical"')
        scalar=scalar.rename(columns={'normalized_crps':'ncrps','arm':'model','cov90':'coverage90'}).assign(role=role)
        queries.append(pd.concat([q,scalar],ignore_index=True))
        fields.append(pd.DataFrame(out.fields))
        print(role,flush=True)
    d=pd.concat(queries,ignore_index=True)
    d.to_csv(HERE/'budget_confirm_queries.csv.gz',index=False)
    pd.concat(fields).to_csv(HERE/'budget_confirm_fields.csv.gz',index=False)
    rows=[]
    for cohort,g in d.groupby('role'):
        for tag,sel in [('selection',[1,2,3]),('transfer',[4,5,6]),('all',[1,2,3,4,5,6]),('peak',[6])]:
            table=g[g['query'].isin(sel)].groupby(['model','file']).ncrps.mean()
            for name in (f'full{width}_42',f'full{width}_43','scale48_42','null48_42'):
                for ref in ['scalar_empirical','joint_prior','correlated_prior','scale48_42','null48_42']:
                    if name!=ref:
                        rows.append(dict(role=cohort,subset=tag,model=name,reference=ref,**calc(table.loc[ref],table.loc[name])))
    pd.DataFrame(rows).to_csv(HERE/'budget_confirm_pairs.csv',index=False)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['freeze','evaluate'])
    args=ap.parse_args()
    device()
    (freeze if args.action=='freeze' else evaluate)()
