"""Privileged controls on earlier source frames, never on current scoring labels."""
import json
import pandas as pd
import torch
from prepare import CACHE,ROLES
from fit_state import device
from source_model import ROOT,Source,inputs,speeds,coefficients,transported

@torch.inference_mode()
def main():
    device()
    w=coefficients()
    assignment=json.loads((ROOT/'folds.json').read_text())
    out=[]
    for role in ROLES:
        data=torch.load(CACHE/(role+'.pt'))
        for fold in ([0,1,2] if role=='fit' else [-1]):
            ids=[i for i,r in enumerate(data['rows']) if role!='fit' or assignment[r['file']]==fold]
            ck=torch.load(ROOT/f'local_{fold}_42.pt')
            net=Source('local').cuda().eval()
            net.load_state_dict(ck['model'])
            for j in range(0,len(ids),10):
                ix=ids[j:j+10]
                px=data['pixel_features'][ix].cuda()
                speed=speeds(px)
                e=(data['truth'][ix]-data['direct'][ix]).cuda()
                s=net(inputs(px)/ck['scale'].cuda())
                rms=lambda field:field.square().mean((1,3,4),keepdim=True).sqrt()
                arms=dict(learned=s,true_sign=e.sign()*s.abs(),true_magnitude=s.sign()*e.abs(),
                          true_rms=s*rms(e)/rms(s).clamp_min(1.e-12),
                          true_sign_rms=e.sign()*s.abs()*rms(e)/rms(s).clamp_min(1.e-12),true_field=e)
                for name,field in arms.items():
                    d=transported(field,speed,w)
                    a=(2*d*e).mean((1,3,4))
                    en=d.square().mean((1,3,4))
                    m=e.square().mean((1,3,4))
                    v=torch.stack((m,a,en),2).cpu().numpy()
                    for i,seq in zip(ix,v):
                        row=data['rows'][i]
                        out.extend(dict(split=role,**row,fold=fold,control=name,lead=t+1,mse=mse,
                            alignment=alignment,energy=energy) for t,(mse,alignment,energy) in enumerate(seq))
    pd.DataFrame(out).to_csv(ROOT/'sign_controls.csv.gz',index=False)

if __name__=='__main__':
    main()
