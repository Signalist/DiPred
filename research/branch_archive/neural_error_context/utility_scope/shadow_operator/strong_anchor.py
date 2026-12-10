"""Source-only shadow with the source-stronger native-free frozen history instead of FFORMA6."""
import sys,os,argparse,json
from pathlib import Path
from shadow_data import HERE,V5,get,device,weights,ROLES,CUTS,sha,CACHE,torch
sys.path.insert(0,str(HERE.parent))
from fixed_history.core import FixedHistory
import train_shadow
from train_shadow import NAMES

class StrongHistory:
    def __init__(self):self.history=FixedHistory(42)
    @torch.inference_mode()
    def __call__(self,x):
        pad=torch.cat((x[:,:,:1].expand(-1,-1,20-x.size(2),-1,-1),x),2)
        return self.history(pad)

def load(role):
    initial=get(role);source=initial['arrays'];stem=HERE/'strong';stem.mkdir(exist_ok=True)
    hashes={p.name:sha(p) for p in (HERE.parent/'fixed_history').glob('*42_1200.pt')};hashes['bank']=sha(HERE.parent/'controls'/(role+'_identity.json'));hashes['implementation']=sha(__file__)
    ident=sha(HERE/(role+'_identity.json'));digest=__import__('hashlib').sha256((ident+json.dumps(hashes,sort_keys=True)).encode()).hexdigest()[:13];path=CACHE/('strong_'+role+'_'+digest+'.pt')
    if path.exists():extra=torch.load(path,map_location='cpu')
    else:
        his=StrongHistory();extra={k:[] for k in ['ff8','ff12','ff20']}
        for i in range(0,len(initial['rows']),6):
            x=source['x'][i:i+6].cuda()
            for cut in CUTS:extra['ff'+str(cut)].append(his(x[:,:,:cut])[:,:,:20-cut if cut<20 else 20].cpu())
        extra={k:torch.cat(v) for k,v in extra.items()};tmp=path.with_suffix('.'+str(os.getpid())+'.tmp');torch.save(extra,tmp);os.replace(tmp,path)
        (stem/(role+'_identity.json')).write_text(json.dumps(dict(role=role,cache=sha(path),initial=ident,deep=hashes),indent=2)+'\n');print('strong source ready',role,len(initial['rows']),flush=True)
    return dict(arrays={**source,**extra},rows=initial['rows'])

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--arms',nargs='+',default=['adapt','no_update','regression','history']);ap.add_argument('--steps',type=int,default=900);ap.add_argument('--seed',type=int,default=42);a=ap.parse_args();device();d={}
    for r in ROLES:
        item=load(r);d[r]=({k:v.cuda() for k,v in item['arrays'].items()},item['rows'],weights(item['rows']))
    for arm in a.arms:train_shadow.train(arm,a.seed,a.steps,d,folder=HERE/'strong')
