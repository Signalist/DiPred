"""Per-window and per-spectrum replay of the native, recovered SimpleRes and CORR versions."""
import torch
from .data import Bases,OUT,ROLES,read_cases
from .score import Scores
from research.ordered_feedback.stream import Stream


@torch.no_grad()
def main():
    base=Bases()
    for role in ROLES:
        uv,rows=read_cases(role)
        for proto in ('A','B'):
            results=Scores(rows)
            for i in range(0,len(uv),5):
                batch=uv[i:i+5].cuda()
                for method in ('native','simple_s109','corr'):
                    stream=Stream(base,method,proto,batch[:,:,:20])
                    for j in range(9):
                        p=stream.issue()
                        y=batch[:,:,20*j+20:20*j+40]
                        results.add(i,j,method,p,y,batch[:,:,:20])
                        if proto=='B':
                            stream.reveal(y)
            results.save(f'base-{role}-{proto}')
            print('baseline',role,proto,flush=True)

if __name__=='__main__':
    main()
