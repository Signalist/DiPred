"""Direct matched-clock and information comparisons, including the zero-residual boundary control."""
import pandas as pd
from .data import OUT,ROLES
from .summarize import interval


def main():
    results=[]
    for role in ROLES:
        for proto in ('A','B'):
            reset=pd.read_csv(OUT/f'reset-{role}-{proto}.csv.gz')
            for clock in ('boundary','within'):
                f=reset[reset.clock==clock].groupby('file').mean(numeric_only=True)
                for model in ('within/R','boundary/R','within/X','boundary/X'):
                    for ref in ('r_step','native'):
                        results.append(dict(role=role,protocol=proto,test='clock',clock=clock,
                                            target=model,reference=ref,mse=f[model].mean(),**interval(f[model],f[ref])))
            info=pd.read_csv(OUT/f'information-{role}-{proto}.csv.gz')
            for clock,sub in [('cold',info[info.block==1]),('warm',info[info.block>1])]:
                f=sub[sub.n==41].groupby(['file','arm']).mse.mean().unstack()
                for model,ref in [('RHB','RH'),('RB','R'),('RHB','RB')]:
                    results.append(dict(role=role,protocol=proto,test='information',clock=clock,
                                        target=model,reference=ref,mse=f[model].mean(),**interval(f[model],f[ref])))
    pd.DataFrame(results).to_csv(OUT/'clock-and-information.csv',index=False)

if __name__=='__main__':
    main()
