"""Refit both the local transition and the readout when the trajectory budget is reduced."""
import json
import pandas as pd
from .data import Bases,OUT,read_cases,common_tape,common_windows
from .fit import fit_operators,fit_readouts,load_weights
from .model import correct


def main():
    base=Bases()
    fit,rows=read_cases('fit')
    val,meta=read_cases('selection')
    for proto in ('A','B'):
        tape=common_tape(base,'fit',proto,fit,rows)
        evaluation=common_tape(base,'selection',proto,val,meta)
        order=json.loads((OUT/f'information-{proto}.json').read_text())['file_order']
        indices={r['file']:i for i,r in enumerate(rows)}
        scores=[]
        for n in (5,15,41):
            ix=[indices[k] for k in order[:n]]
            if n==41:
                ops,heads=load_weights(proto)
            else:
                ops=fit_operators(fit[ix],tape[ix],proto)
                heads=fit_readouts(fit[ix],tape[ix],proto,ops)
                state=dict(operators={k:v.tolist() for k,v in ops.items()},
                           heads={'/'.join(k):v.tolist() for k,v in heads.items()},files=order[:n])
                (OUT/f'weights-{proto}-{n}.json').write_text(json.dumps(state)+'\n')
            for i,j,h,r,b,p,y in common_windows(val,evaluation,proto):
                for arm in ('residual','conditioned','physical','direct','scrambled'):
                    e=(correct(arm,h,r,b,b,ops,heads['native',arm])-y).double()
                    for q,(m,d) in enumerate(zip(e.square().flatten(1).mean(1).tolist(),
                                          (e-e.mean(2,keepdim=True)).square().flatten(1).mean(1).tolist())):
                        row=meta[i+q]
                        scores.append(dict(n=n,arm=arm,file=row['file'],start=row['start'],block=j+1,mse=m,dynamic=d))
        pd.DataFrame(scores).to_csv(OUT/f'efficiency-{proto}.csv.gz',index=False)
        print('efficiency',proto,flush=True)

if __name__=='__main__':
    main()
