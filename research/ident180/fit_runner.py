import sys
from .bfit import *
def run():
    for seed in SEEDS:
        for parent,shared,name in [('B3',False,'B3parent'),('patch',True,'shared')]:
            folder=parameters('B',name,seed);folder.mkdir(exist_ok=True,parents=True)
            if (folder/'fit.json').exists():continue
            t=tick();torch.cuda.reset_peak_memory_stats();w=calibrate(seed,parent,shared)
            torch.save({k:v.cpu() for k,v in w.items()},folder/'model.pt')
            save(folder/'fit.json',dict(seed=seed,weight=digest(folder/'model.pt'),**cost(t,train_blocks=324,updates=1)))
        for feature,kind in [('prior','support'),('prior','next'),('basis','support'),('basis','next'),('basis','direct')]:
            name=feature+'_'+kind
            if (parameters('B',name,seed)/'fit.json').exists():continue
            train(seed,name,feature,kind);print('fit',seed,name,flush=True)
if __name__=='__main__':run()
