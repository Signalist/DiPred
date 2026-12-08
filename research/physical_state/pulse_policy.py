"""Post-hoc matched pulse directions. A fixed fifth-window intervention, then four identical frozen tail steps."""
import pandas as pd
import torch
from .data import Bases,OUT,ROLES,common_tape,read_cases
from .fit import load_weights
from .model import ARMS,correct
from .score import Scores
from .stream import Forecast


class PulseForecast(Forecast):
    def __init__(self,observed,arm='physical',base=None):
        super().__init__(observed,'A',arm,base)
        self.pulse_arm=arm

    def issue(self):
        self.arm=self.pulse_arm if self.block==4 else 'reference'
        return super().issue()


@torch.no_grad()
def main():
    base=Bases()
    ops,w=load_weights('A')
    for role in ROLES:
        uv,rows=read_cases(role)
        common=common_tape(base,role,'A',uv,rows)
        scores=Scores(rows)
        native=[]
        for i in range(0,len(uv),5):
            seq=uv[i:i+5].cuda()
            tape=common[i:i+5].cuda()
            x=seq[:,:,:20]
            for arm in ('reference',*ARMS):
                h=x
                for j in range(9):
                    if j<5:
                        b,p=tape[:,j].unbind(1)
                        if j==4 and arm!='reference':
                            p=correct(arm,h,h-tape[:,j-1,0],b,p,ops,w['strong',arm])
                    else:
                        b=base.e.native(h.contiguous())
                        p=base.issue('affine_mask',x,h,j)
                    y=seq[:,:,20*j+20:20*j+40]
                    scores.add(i,j,arm,p,y,x)
                    if j>=4:
                        mse=(b-y).double().square().mean((1,2,3,4))
                        for k,v in enumerate(mse.tolist()):
                            row=rows[i+k]
                            native.append(dict(file=row['file'],start=row['start'],block=j+1,arm=arm,mse=v))
                    h=p
        scores.save(f'pulse-{role}-A')
        pd.DataFrame(native).to_csv(OUT/f'pulse-{role}-A-native.csv.gz',index=False)
        print('matched pulse',role,flush=True)

if __name__=='__main__':
    main()
