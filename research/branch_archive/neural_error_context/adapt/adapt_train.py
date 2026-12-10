"""Original-source fit/selection, with labels separated from frozen legal bridge features."""
import argparse,csv,json,os,time
from pathlib import Path
import numpy as np
import torch
from fit_state import device,load_split,probability
from common import load
from state_data import file_hash
from adapt_model import Context,Calibrator,simple,ROOT
STUDY=ROOT.parents[1]/'transferable_residuals'
SOURCEMAN=STUDY.parent/'residual_state_20x20/results/cache.json'
TMP=Path(os.environ.get('DIPRED_V5_ADAPT_CACHE','/tmp/dipred-v5-adapt-packed'))
HPT=STUDY/'reference/history_adapt/learned_risk_42.pt'

def shifted(x,b,v,role,ix):
    m=x.mean(2,keepdim=True)
    if role=='fit':
        gen=torch.Generator(device=x.device);gen.manual_seed(58127+ix)
        shape=(len(x),2,1,1,1)
        gain=(torch.rand(shape,device=x.device,generator=gen)*2.5-.9).exp()
        offset=(torch.rand(shape,device=x.device,generator=gen)*2-1)*(x[:,:,-1:]-m)*1.4
    else:
        lead=torch.linspace(0,1,20,device=x.device)[None,None,:,None,None]
        gain=1.5+.8*lead;offset=.8*(x[:,:,-1:]-m)
    return [m+gain*(z-m)+offset for z in (b,v)]

def fingerprints(role):
    return dict(data=json.loads(SOURCEMAN.read_text())['splits'][role]['cache'],motion=file_hash(ROOT/'motion.pt'),
        strong= file_hash(STUDY.parent/'residual_state_20x20/weights/direct_long_42_best.pt'),
        history=file_hash(HPT),model=file_hash(ROOT/'adapt_model.py'),prep=file_hash(ROOT/'adapt_train.py'))

@torch.no_grad()
def prepare(role):
    tmp=TMP/role;tmp.mkdir(parents=True,exist_ok=True);ids=fingerprints(role)
    lock=tmp/'receipt.json'
    if lock.exists() and json.loads(lock.read_text())==ids:
        return torch.load(tmp/'packed.pt',map_location='cuda')
    r=load_split(role);base=load(role);assert base['rows']==r['rows']
    x,b,v,y=[z.cuda() for z in (r['x'],r['b'],base['base'],r['y'])];rows=r['rows'];del r,base
    enc=Context();common=[];nom=[];stress=[]
    for i in range(0,len(x),5):
        xx=x[i:i+5];bb=b[i:i+5];vv=v[i:i+5]
        ctx=enc.prepare(xx)
        data=enc.packed(xx,bb,vv,ctx)
        alt=enc.packed(xx,*shifted(xx,bb,vv,role,i),prepared=ctx)
        common.append([z.half() if j in (2,5) else z for j,z in enumerate(data[:6])])
        nom.append([data[6].half(),*data[7:]])
        stress.append([alt[6].half(),*alt[7:]])
    def collate(ls):return [torch.cat(a) for a in zip(*ls)]
    packet=dict(x=x,y=y,rows=rows,common=collate(common),nom=collate(nom),stress=collate(stress))
    partial=tmp/'packed.part';torch.save(packet,partial);partial.replace(tmp/'packed.pt')
    lock.write_text(json.dumps(ids,indent=2)+'\n')
    return packet

def get(d,idx,view):
    return [z[idx].float() for z in [*d['common'],*d[view]]]

def check(tr):
    idx=[0,-1];p=get(tr,idx,'nom');y=tr['y'][idx]
    torch.manual_seed(42);m=Calibrator().cuda();opt=torch.optim.AdamW(m.parameters(),lr=.003)
    hist=[]
    for j in range(101):
        z,g,d=m(p);loss=(z-y).square().mean()/.02**2
        opt.zero_grad(set_to_none=True);loss.backward()
        hist.append([j,float(loss)*.02**2,float(m.steps[-1].weight.grad.norm()),float(m.decoder[-1].weight.grad.norm()),float(d.abs().max())])
        if j<100:opt.step()
    q=tr['x'][[0]];enc=Context();changed=q.clone();changed[:,:,12:]+=.12
    pp=[enc.motion(*[a[:,:,9+j] for j in (0,1,2)]) for a in [q,changed]]
    assert torch.equal(*pp)
    assert hist[-1][1]<hist[0][1] and hist[1][2]>0 and hist[-1][4]>0
    (ROOT/'micro.json').write_text(json.dumps(dict(initial=hist[0],final=hist[-1],step1_adapter_grad=hist[1][2],future_rewrite_support_max=float((pp[0]-pp[1]).abs().max()),columns=['step','mse','grad_step','grad_output','signed_absmax']),indent=2)+'\n')
    np.savetxt(ROOT/'micro.csv',hist,delimiter=',',header='step,mse,grad_step,grad_output,signed_absmax',comments='')

def fit(arm,seed,steps,tr,va,tag):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    idx=rng.choice(len(tr['y']),(steps,6),p=probability(tr['rows']));which=rng.random(steps)<.35
    p0=torch.tensor(probability(va['rows']),device='cuda',dtype=torch.float);m=Calibrator(arm).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);best=float('inf');start=time.perf_counter()
    path=ROOT/f'a_{arm}_{seed}{tag}.pt'
    with path.with_suffix('.csv').open('w') as f:
        log=csv.writer(f);log.writerow(['step','mse','first','early','late','energy','gate','grad','val_nom','val_stress','criterion','seconds'])
        for j in range(steps+1):
            val=[None,None];score=None
            if j%150==0 or j==steps:
                with torch.no_grad():
                    for k,view in enumerate(('nom','stress')):
                        z=torch.cat([m(get(va,slice(i,i+5),view))[0] for i in range(0,len(va['rows']),5)])
                        mse=(z-va['y']).square().mean((1,2,3,4));val[k]=float(p0@mse)
                score=.8*np.log(val[0])+.2*np.log(val[1])
                if score<best:
                    best=score;temp=path.with_suffix('.tmp');torch.save(dict(weights=m.state_dict(),arm=arm,seed=seed,step=j,budget=steps,selection_score=score,validation=val),temp);temp.replace(path)
            if j==steps:log.writerow([j,None,None,None,None,None,None,None,*val,score,time.perf_counter()-start]);break
            ix=idx[j];p=get(tr,ix,'stress' if which[j] else 'nom');y=tr['y'][ix]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z,g,d=m(p);ft=(z-y).square().mean((0,1,3,4));loss=ft.mean()/.02**2
            opt.zero_grad(set_to_none=True);loss.backward();grad=torch.nn.utils.clip_grad_norm_(m.parameters(),3)
            opt.param_groups[0]['lr']=.001 if j<steps*2/3 else .0003;opt.step()
            log.writerow([j,float(ft.mean()),float(ft[0]),float(ft[:5].mean()),float(ft[-5:].mean()),float(d.square().mean()),float(g.mean()),float(grad),*val,score,time.perf_counter()-start])
            if j%150==0:f.flush()
    print(arm,seed,torch.load(path)['validation'],time.perf_counter()-start,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--arms',nargs='+',default=['adapt','no_adapt','fixed','convex','h_only','q_only','direct_y']);ap.add_argument('--seeds',type=int,nargs='+',default=[42]);ap.add_argument('--steps',type=int,default=1800);ap.add_argument('--tag',default='');ap.add_argument('--micro',action='store_true');ap.add_argument('--prepare',action='store_true');a=ap.parse_args();device()
    print('prepare cache',flush=True);tr=prepare('fit');va=prepare('source_selection');print('ready',len(tr['rows']),len(va['rows']),flush=True)
    if a.micro:check(tr)
    if not a.prepare:
        for seed in a.seeds:
            for arm in a.arms:fit(arm,seed,a.steps,tr,va,a.tag)
