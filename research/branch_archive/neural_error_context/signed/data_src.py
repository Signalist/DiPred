"""Cache only past-derived H and the same single issued q on source or labelled stress views."""
from paths import HERE,TRANSFER
import hashlib,json,os,torch
from pathlib import Path
from operator_net import scale
from readout_parts import restore_parts
from prefix_reliability import batch
from train_rel import views
from state_data import file_hash
CACHE=Path(os.environ.get('DIPRED_SIGNED_CACHE','/tmp/dipred-v5-signed-241'))

def digest(role):
    inputs=TRANSFER.parent/'reference_error_states'/'inputs.json'
    return dict(role=role,source_cache=json.loads(inputs.read_text())[role]['cache'],hist=file_hash(TRANSFER/'reference/history_adapt/learned_risk_42.pt'),
                q=file_hash(TRANSFER/'mean/biv_42_2250.pt'),views=file_hash(TRANSFER/'mean/reference_reliability/train_rel.py'),
                data_code=file_hash(Path(__file__)),schema=3)
@torch.inference_mode()
def prepare(role):
    sig=digest(role);CACHE.mkdir(exist_ok=True,parents=True)
    f=CACHE/(role+'_'+hashlib.sha256(json.dumps(sig,sort_keys=True).encode()).hexdigest()[:12]+'.pt')
    if f.exists():
        a=torch.load(f,map_location='cpu');assert a['identity']==sig;return a
    model=restore_parts('learned_risk',42);x,q,y,meta=batch(role);results={};names=['nominal','train1','train2'] if role=='fit' else ['nominal','slow','noise']
    for k,name in enumerate(names):
        fields=[]
        for i in range(0,len(x),6):
            sl=slice(i,i+6);g=torch.Generator(device='cuda').manual_seed(17388+57*k+i)
            hx,qq,yy=views(x[sl],q[sl],y[sl],g,'train' if name.startswith('train') else name);h=model(hx)
            fields.append([a.cpu() for a in (hx,qq,yy,h)])
        results[name]=[torch.cat(col) for col in zip(*fields)]
    obj=dict(identity=sig,views=results,rows=meta);temp=f.with_suffix('.'+str(os.getpid())+'.tmp');torch.save(obj,temp);os.replace(temp,f)
    return obj
if __name__=='__main__':
    from fit_state import device
    device()
    for role in ['fit','source_selection']:
        d=prepare(role);print(role,len(d['rows']),flush=True)
