"""Exercise legally issued, cached and X-only paths; test actual tiny-file training gradients."""
import argparse,csv,json,os,sys,tempfile,time,subprocess
from pathlib import Path
import numpy as np,pandas as pd
from paths import HERE
from operator_net import build_model,torch
from issue_signed import SignedIssue,SignedFields,load_net
from fit_state import device,load_split
from data_src import prepare
from state_data import UNIT,acquire,unpack

@torch.no_grad()
def issue(registry):
    d=json.loads((HERE/registry).read_text());tag=d['candidate'];prefix=registry.split('_freeze')[0];source=load_split('source_selection');x=source['x'][:1].cuda();root=SignedIssue(tag,registry);n=root.native
    b,f,_,count=acquire(n.native,x);v=b+UNIT*unpack(n.direct((f-n.norm['mean'])/n.norm['scale'])[0]);cached=root.fields.predict(x,b,v)
    outputs=[];times=[]
    x_only=next(t for t,c in d['models'].items() if c['arm'].endswith('xonly'));pure=SignedIssue(x_only,registry);assert pure.native is None
    perturb=(pure.fields.predict(x,b,v)-pure.fields.predict(x,-b,-v)).abs().max().item();assert perturb==0
    fn={'complete':lambda:root.predict(x),'cached_xbv':lambda:root.fields.predict(x,b,v),'frozen_H':lambda:root.fields.history(x),'xonly_retrained':lambda:pure.predict(x)}
    rng=np.random.default_rng(417);diff=None
    for k in range(-2,12):
        for name in rng.permutation(list(fn)):
            torch.cuda.synchronize();t=time.perf_counter();out=fn[name]();torch.cuda.synchronize();ms=(time.perf_counter()-t)*1000
            assert out.shape==x.shape and out.isfinite().all()
            if k>=0:times.append(dict(arm=name,rep=k,ms=ms))
            if name=='complete':diff=(cached-out).abs().max().item()
    with tempfile.TemporaryDirectory() as folder:
        p=Path(folder);np.save(p/'obs.npy',x[0].cpu().numpy());env=dict(os.environ);env.pop('PYTHONPATH',None)
        subprocess.run([sys.executable,str(HERE/'issue_signed.py'),str(p/'obs.npy'),str(p/'out.npy'),'--registry',registry],env=env,check=True);assert np.isfinite(np.load(p/'out.npy')).all()
    pd.DataFrame(times).to_csv(HERE/(prefix+'_timing.csv'),index=False)
    return dict(backbone_calls=count,trajectory=1,xonly_calls=0,xonly_permutation_delta=perturb,cache_vs_reissue_max=diff,shape=list(x.shape),checkpoint=d['models'][tag],gpu=torch.cuda.get_device_name())

def main(registry):
    device();prefix=registry.split('_freeze')[0];ck=issue(registry);tr=prepare('fit');ids=[0,-1];x,q,y,h=[a[ids].cuda() for a in tr['views']['nominal']]
    arm=ck['checkpoint']['arm'];torch.manual_seed(53);net=build_model(arm).cuda();opt=torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=.001);logs=[]
    for t in range(151):
        p,c,d,w,state=net(x,q,h,True);loss=(p-y).square().mean();opt.zero_grad(set_to_none=True);(loss/.02**2).backward();logs.append(dict(update=t,mse=float(loss),neural_increment_rms=float(d.square().mean().sqrt()),value_grad=float(net.value[0].weight.grad.norm()),state_var=float(state.var())))
        if t<150:opt.step()
    df=pd.DataFrame(logs);df.to_csv(HERE/(prefix+'_microfit.csv'),index=False);assert df.loc[0,'neural_increment_rms']==0 and df.value_grad.iloc[1:5].max()>0 and df.mse.iloc[-1]<df.mse.iloc[0]
    ck.update(micro_start=df.mse.iloc[0],micro_end=df.mse.iloc[-1],first_step_grad=df.value_grad.iloc[1]);(HERE/(prefix+'_audit.json')).write_text(json.dumps(ck,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('registry');main(p.parse_args().registry)
