"""One held-out 20-lead forecast per source-trained frozen encoder; true input variants are offline oracles."""
import pandas as pd
import torch
from .data import Bases,OUT,ROLES,read_cases,common_tape,common_windows
from .delay import load,center,UNIT


@torch.no_grad()
def main():
    base=Bases()
    for proto in ('A','B'):
        models={name:load(proto,name)[0] for name in ('physical','residual','scrambled')}
        for role in ROLES:
            uv,rows=read_cases(role)
            tape=common_tape(base,role,proto,uv,rows)
            records=[]
            for i,j,h,r,b,p,y in common_windows(uv,tape,proto):
                history=uv[i:i+len(y),:,20*j:20*j+20].cuda()
                past_r=history-tape[i:i+len(y),j-1,0].cuda() if j else torch.zeros_like(h)
                for name,net in models.items():
                    is_res=name=='residual'
                    target=center(y-b if is_res else y)
                    for source,seq in [('measured_history',past_r if is_res else history),
                                       ('available_history',r if is_res else h)]:
                        mu=seq.mean(2)
                        z=net.encoder(torch.cat([center(seq).flatten(1,2)/UNIT,mu/.15],1))
                        pred=UNIT*center(net.decoder(z).reshape_as(y))
                        spatial=z.flatten(2).double()
                        spatial-=spatial.mean(2,keepdim=True)
                        eigen=torch.linalg.eigvalsh(spatial@spatial.mT).clamp_min(0)
                        freq=eigen/eigen.sum(1,keepdim=True).clamp_min(1e-20)
                        rank=(-(freq*freq.clamp_min(1e-20).log()).sum(1)).exp()
                        metrics=torch.stack([(pred-target).double().square().flatten(1).mean(1),
                                             target.double().square().flatten(1).mean(1),
                                             pred.double().square().flatten(1).mean(1),rank],1).tolist()
                        for n,(mse,zero,power,eff) in enumerate(metrics):
                            row=rows[i+n]
                            records.append(dict(file=row['file'],start=row['start'],block=j+1,re=row['re'],kind=name,
                                                source=source,mse=mse,zero_mse=zero,power=power,effective_rank=eff))
            pd.DataFrame(records).to_csv(OUT/f'delay-diagnostic-{role}-{proto}.csv.gz',index=False)
            print(role,proto,flush=True)

if __name__=='__main__':
    main()
