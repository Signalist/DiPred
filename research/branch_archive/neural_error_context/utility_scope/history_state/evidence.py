"""Build an independently re-initialized causal rollout and past forecast-error sample moments."""
from local_paths import ROOT,MIX,get,torch,device
from transition import HistoryTransition
from issue_mixed import restore_mixed
from operator_net import scale
import hashlib,json,os
from pathlib import Path

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def history_model():
    ck=torch.load(ROOT/'history.pt',map_location='cpu');n=HistoryTransition().cuda().eval().requires_grad_(False);n.load_state_dict(ck['weights']);return n
@torch.inference_mode()
def history_evidence(model,x):
    cur=model(x,20);means=[];seconds=[];motions=[];counts=[]
    allparts=[]
    for cut in (6,10,14):
        issued=model(x[:,:,:cut],20-cut)
        allparts.append((x[:,:,cut:]-issued,issued-x[:,:,cut-1:cut]))
    for left,right in ((0,2),(2,5),(5,9),(9,14)):
        er=torch.cat([a[:,:,left:right] for a,b in allparts if a.size(2)>left],2)
        move=torch.cat([b[:,:,left:right] for a,b in allparts if b.size(2)>left],2)
        means.append(er.mean(2));seconds.append(er.square().mean(2));motions.append(move.mean(2));counts.append(er.size(2))
    return cur,torch.stack(means,2),torch.stack(seconds,2),torch.stack(motions,2)

def bundle(role):
    source=get(role);fingerprint={'source':source['identity'],'history':sha(ROOT/'history.pt'),'code':sha(Path(__file__)),'transition':sha(ROOT/'transition.py'),'A':sha(MIX/'mixed_signed_42_1500.pt'),'AX':sha(MIX/'mixed_xonly_42_1500.pt')}
    dest=Path(os.getenv('DIPRED_HISTORY_STATE_CACHE','/tmp/dipred-history-state-v6'));dest.mkdir(exist_ok=True);p=dest/(role+'_'+hashlib.sha256(json.dumps(fingerprint,sort_keys=True).encode()).hexdigest()[:18]+'.pt')
    if p.exists():
        obj=torch.load(p,map_location='cpu');assert obj['identity']==fingerprint;return obj
    hist=history_model();a=restore_mixed('mixed_signed_42_1500','priority_freeze.json');ax=restore_mixed('mixed_xonly_42_1500','priority_freeze.json');src=source['inputs'];parts={k:[] for k in ['anchor','xanchor','transition','bias','err2','motion']}
    with torch.inference_mode():
        for i in range(0,len(source['rows']),6):
            inp=[src[k][i:i+6].cuda() for k in ('x','q','h','e','s')]
            for k,value in zip(parts,(a(*inp),ax(*inp),*history_evidence(hist,inp[0]))):parts[k].append(value.cpu())
    contents=dict(inputs={**src,**{k:torch.cat(v) for k,v in parts.items()}},rows=source['rows'],identity=fingerprint)
    tmp=p.with_suffix('.'+str(os.getpid())+'.tmp');torch.save(contents,tmp);os.replace(tmp,p)
    print('built',role,len(source['rows']),flush=True);return contents
if __name__=='__main__':
    device()
    for r in ('fit','sim_fit','source_selection','sim_validation'):bundle(r)
