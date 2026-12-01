"""Release each autonomous method on the same whole-record prefix grid, using no later measurements."""
import argparse
import pandas as pd
import torch
from .data import Episodes,ROOT,groups
from .boundary_path import BoundaryPath,file as boundary_file
from .conditional_path import Corrector,model_file
from .projected import Projected,file as projected_file
from .lag_filter import FieldPath
from .modal import Modal,file as modal_file
from .components import components
from .metrics import record
from wake_audit.engines import Suite
from wake_audit.evaluate import configure


class Forecast:
    def __init__(self,d,name,seed=42,backbone=42,calibration_backbone=None):
        self.d=d;self.name=name;self.seed=seed;self.backbone=backbone
        cb=backbone if calibration_backbone is None else calibration_backbone
        if name.startswith(('modal_','boundary_','projected_','cond_')):
            family,arm=name.split('_',1)
            key=arm
            if arm.endswith('_oof'):arm=arm[:-4]
            self.action=next((a for a in ('reverse','flip_start','drop_start','equal_plus','equal_minus','energy') if arm==a or arm in ('isotropic_'+a,'fixed_'+a)),'normal')
            if self.action!='normal':
                arm='isotropic' if arm.startswith('isotropic_') else ('fixed' if arm.startswith('fixed_') else 'ordered')
                key=arm+('_oof' if key.endswith('_oof') else '')
            if family=='modal':
                self.path=Modal(d,arm,seed,cb)
                self.w=torch.load(modal_file(d,key,seed,cb),map_location='cuda')['w']
                system=self.path.system
            elif family=='boundary':
                self.path=BoundaryPath(d,arm,cb,seed)
                self.w=torch.load(boundary_file(d,key,seed,cb),map_location='cuda')['w']
                system=self.path.model
            elif family=='projected':
                self.path=Projected(d,cb,arm)
                self.w=torch.load(projected_file(d,key,seed,cb),map_location='cuda')['w']
                system=self.path.system
            else:
                self.path=Corrector(d,cb,arm)
                self.w=None if arm=='independent' else torch.load(model_file(d,key.replace('_oof','_crossfit'),seed,cb),map_location='cuda')['w']
                system=self.path.field.system
            if cb!=backbone:
                if d!='forced':raise ValueError('DiPred has one frozen checkpoint')
                system.base=Suite(seed=backbone).network('full')
        elif d=='forced':self.suite=Suite(seed=backbone)
        else:self.field=FieldPath(d,backbone)

    @torch.inference_mode()
    def __call__(self,x,H):
        if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or H%20 or not 20<=H<=1200:
            raise ValueError('requires B by 2 by 20 by 32 by 64, and a multiple of 20 in [20,1200]')
        n=self.name;parts=[]
        if n.startswith(('modal_','boundary_','projected_','cond_')):
            self.path.initialize(x,H,None,None)
            for t in range(0,H,20):
                action=self.action
                if action=='flip_start':action=('flip_start' if n.startswith('modal_') else 'reverse') if t==0 else 'normal'
                parts.append(self.path.step(t,self.w,action)[0])
        elif self.d=='forced':
            arm={'native':'full','strong':'handoff'}.get(n,n)
            return self.suite.run(arm,x,H)[0]
        else:
            sys=self.field.system;h=x
            if n=='mean':return x.mean(2,keepdim=True).expand(-1,-1,H,-1,-1)
            ref=None if n=='native' else sys.reference(x,H)
            if n not in ('native','strong','flat'):raise ValueError(n)
            for t in range(0,H,20):
                b=sys.base(h);v=b
                if n!='native':
                    r=ref[:,:,t:t+20]
                    v=sys.center(x,h,b,r,t)
                    if n=='flat':v=b+self.field.flat(x,h,b,t,r[:,:,:1],v-b)
                h=v.contiguous();parts.append(h)
        return torch.cat(parts,2)


def cases(data,H,prefixes,role):
    if prefixes=='original':return data.cases(H,role)
    rows=[]
    for row in data.rows:
        length=data.arrays[row['file']].shape[1]
        # Grid origins are fixed relative to the beginning of the record; longer horizons may omit late origins.
        # Wing records are 868 frames: two nonoverlapping 420-frame records, or one 820-frame record.
        for start in range(0,length-H-19,420):
            rows.append(dict(row,start=start))
    return rows


@torch.inference_mode()
def score(d,names,role,H,layout,seed,b,cb):
    data=Episodes(d,role);samples=cases(data,H,layout,role)
    if not samples:raise ValueError((role,H))
    folder=ROOT/'results'/'matched';folder.mkdir(parents=True,exist_ok=True)
    basis=torch.load(ROOT/'weights'/f'gain_bank_{d}.pt',map_location='cuda')['basis'][:,:2].contiguous()
    for name in names:
        model=Forecast(d,name,seed,b,cb)
        out=[]
        for batch in groups(samples,8):
            # Only the prefix is read into the deployed forecast call.
            x=data.load(batch,0).contiguous()
            forecast=model(x,H)
            y=data.load(batch,H)[:,:,20:]
            if not torch.isfinite(forecast).all():raise RuntimeError('nonfinite '+name)
            for t in range(0,H,20):
                v=forecast[:,:,t:t+20];truth=y[:,:,t:t+20]
                record(out,d,seed,role,name,batch,t,v,truth)
                previous_y=y[:,:,t-1] if t else x[:,:,-1]
                previous_v=forecast[:,:,t-1] if t else x[:,:,-1]
                comp=components(x,truth,v,basis,previous_y,previous_v)
                for row,extra in zip(out[-len(batch):],comp):row.update(extra)
        df=pd.DataFrame(out);df['backbone_seed']=b;df['calibration_backbone_seed']=b if cb is None else cb
        dest=folder/f'{d}_{role}_{H}_{layout}_b{b}_c{b if cb is None else cb}_s{seed}_{name}.csv.gz'
        df.to_csv(dest,index=False)
        print(d,name,role,H,len(samples),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('domain');p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--role',choices=('dev','test'),default='dev');p.add_argument('--horizon',type=int,default=400)
    p.add_argument('--layout',choices=('original','grid'),default='grid');p.add_argument('--seed',type=int,default=42)
    p.add_argument('--backbone',type=int,default=42);p.add_argument('--calibration-backbone',type=int)
    a=p.parse_args();configure('cuda');score(a.domain,a.arms,a.role,a.horizon,a.layout,a.seed,a.backbone,a.calibration_backbone)
