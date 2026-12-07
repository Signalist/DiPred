"""Fresh X-only physical issue, backbone intervention, throughput, and independent score reconstruction."""
import sys
import time
import numpy as np
import pandas as pd
import torch
from registry import ROOT,CACHE,read,save,sha
from data import batches
from release import pad,timing
from predict_prefix import Predictor
from models.routing import apply,design
from scores import QUERIES,queries
from assess import load_law
from risk import members

def averages(r):
    return r.groupby(['domain','file']).mse.mean().mean()

@torch.inference_mode()
def audit():
    lock=read(ROOT/'candidate_lock.json')
    out=ROOT/'runs/locked'
    primary=Predictor(lock['diagnostic_center'])
    keep=Predictor(lock['deployment'])
    hist=Predictor('history_only')
    engine=primary.engine
    audit=[];diagnosis=[];speed=[]
    first=True
    precision={}
    for role in ('validation','outer','fresh','old_panel'):
        expected=pd.read_csv(out/(role+'_point.csv.gz'))
        for z,_ in batches(role):
            x=z['x'].cuda()
            y=z['y'].numpy()
            # Issue first. Neither deployment method has a target argument.
            result=primary(x)
            base=keep(x)
            pure=hist(x)
            for name,p in [(primary.arm,result),(keep.arm,base),(hist.arm,pure)]:
                diff=p.cpu().numpy().astype('float64')-y
                err=diff**2
                avg=diff.mean(2,keepdims=True)
                rowerr=err.mean((1,2,3,4))
                for i,(r,v) in enumerate(zip(z['rows'],rowerr)):
                    channels=err[i].mean((1,2,3))
                    ls=err[i].mean((0,2,3))
                    audit.append(dict(role=role,arm=name,**r,mse=v,u=channels[0],v=channels[1],
                        mean_field=np.mean(avg[i]**2),dynamic=np.mean((diff[i]-avg[i])**2),
                        **{'L%02d'%(j+1):val for j,val in enumerate(ls)}))
            if first:
                assert not hasattr(hist,'engine')
                poison=torch.full_like(x,torch.nan)
                buffer=torch.cat([x,poison],2)
                observed=buffer[:,:,:20].contiguous()
                assert torch.equal(observed,x)
                repeat=primary(x)
                attacked=primary(observed)
                precision=dict(ordinary_repeat_max=float((repeat-result).abs().max()),
                               poisoned_tail_max=float((attacked-result).abs().max()))
                torch.testing.assert_close(repeat,result,rtol=2e-6,atol=5e-8)
                torch.testing.assert_close(attacked,result,rtol=2e-6,atol=5e-8)
                # On the padded cutoff inputs, changing observations after the origin cannot
                # change the issued fields. It must change their retrospective labels.
                revised=x.clone()
                for cut in (10,14):
                    revised.copy_(x);revised[:,:,cut:]+=x.abs().mean()
                    assert torch.equal(pad(revised[:,:,:cut]),pad(x[:,:,:cut]))
                    hh1=engine.only_history(pad(x[:,:,:cut]))[0]
                    hh2=engine.only_history(pad(revised[:,:,:cut]))[0]
                    torch.testing.assert_close(hh1,hh2,rtol=2e-6,atol=5e-8)
                    assert not torch.equal(revised[:,:,cut:cut+6]-hh2[:,:,:6],x[:,:,cut:cut+6]-hh1[:,:,:6])
                sample=x[:1].contiguous()
                for name,fn in [('affine',keep),('with_context',primary),('history_only',hist)]:
                    fn(sample)
                    times=[timing(lambda:fn(sample))[1]*1000 for _ in range(12)]
                    speed.append(dict(arm=name,median_ms=np.median(times),p90_ms=np.percentile(times,90)))
                first=False
            # Same trained weights. Replace the full-issue native directions but leave
            # the originally observed error state fixed. Separate matched refit is in P05.
            b,v=engine.bv(x)
            p=engine.full(x,x[:,:,-1:].expand_as(x),x[:,:,-1:].expand_as(x))
            _,a=design(x,p['history'],p['ridge'],z['support'].cuda(),primary.arm)
            changed=apply(p['affine'],a,primary.model)
            for i,r in enumerate(z['rows']):
                diagnosis.append(dict(role=role,**r,replace_bv_output_rms=float((changed[i]-result[i]).square().mean().sqrt()),
                    replace_bv_mse=float((changed[i]-z['y'][i].cuda()).square().mean()),history_mse=float((pure[i]-z['y'][i].cuda()).square().mean())))
        replay=pd.DataFrame([a for a in audit if a['role']==role])
        keys=['domain','file','rate','origin','arm']
        cols=['mse','mean_field','dynamic','u','v']+['L%02d'%i for i in range(1,21)]
        joined=replay.merge(expected[keys+cols],on=keys,validate='one_to_one')
        assert len(joined)==len(replay)
        # Original release uses the whole-file batch for simulations. Independent replay
        # receives only selected windows; report actual numeric differences.
        rel=(joined.mse_x-joined.mse_y).abs()/(joined.mse_y+1e-12)
        if float(rel.max())>.003:raise ValueError((role,float(rel.max())))
        for col in cols:
            np.testing.assert_allclose(joined[col+'_x'],joined[col+'_y'],rtol=.004,atol=4e-9,err_msg=role+'/'+col)
    pd.DataFrame(audit).to_csv(out/'reissued.csv.gz',index=False)
    pd.DataFrame(diagnosis).to_csv(out/'dependency.csv.gz',index=False)
    pd.DataFrame(speed).to_csv(out/'latency.csv',index=False)
    law=load_law(CACHE/'risk_fit.pt')
    receipts=[]
    for role in ('validation','outer','fresh','old_panel'):
        raw=torch.load(out/(role+'_members.pt'),map_location='cpu')
        scored=pd.read_csv(out/(role+'_prob.csv.gz'))
        # Independently calculate scalar empirical scores directly from pairwise distances.
        mats=[]
        for v in raw:
            arr=v['values'].numpy().astype('float64');y=v['truth'].numpy().astype('float64')
            L,U=np.quantile(arr,[.05,.95],axis=0)
            diffs=[y-L,y-U]
            score=np.stack([np.abs(arr-y).mean(0)-.5*np.abs(arr[:,None]-arr[None]).mean((0,1)),
                np.maximum(.05*diffs[0],-.95*diffs[0]),np.maximum(.95*diffs[1],-.05*diffs[1]),
                (y>=L)&(y<=U),U-L,y<L,y>U,arr.mean(0)-y],-1)
            mats.append(score)
        cols=['crps','pb05','pb95','coverage','width','below','above','bias']
        err=np.abs(np.concatenate(mats)-scored[cols].to_numpy()).max()
        assert err<1e-9,(role,err)
        # Reproduce the entire field law for the first physical file of each role.
        z=next(iter(batches(role)))[0]
        x=z['x'][:1].cuda();row=z['rows'][0]
        from models.routing import forecast
        mu=forecast(z,primary.model)[:1]
        matched=members(x,z['support'][:1].cuda(),z['p']['ridge'][:1].cuda(),mu,law,row)
        for k,v in matched.items():
            rr=next(rec for rec in raw if rec['row']==row and rec['arm']==k)
            assert torch.equal(rr['values'],v[:,0].cpu()),k
        receipts.append(dict(role=role,prob_rows=len(scored),query_recalculation_max_abs=err,reissued_laws=len(matched)))
    save(out/'replay.json',dict(roles=receipts,roundoff=precision,no_future='poisoned future; cut labels change and cut issues invariant',history_construction='no native object',point_rows=len(audit)))
if __name__=='__main__':audit()
