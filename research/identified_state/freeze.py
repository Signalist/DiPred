from .core import *
from .model import OutputLinear
from .train import GRID


def run():
    learn=w.read_json(OUT/'learned.json');grid=w.read_json(OUT/'grid.json')
    costs={a:min(np.mean(learn['scores'][a],axis=1)) for a in ('cosa','linear')}
    costs['grid']=min(pd.DataFrame(grid['trials']).groupby('ridge').mse.mean())
    v=pd.read_csv(OUT/'oracle-fit-selection.csv.gz')
    q=v[(v.arm=='cross')&(v.role=='selection')].groupby(['seed','file'])[['legal','base']].mean().groupby('seed').mean()
    gains=(1-q.legal/q.base)*100
    w.save_json(OUT/'freeze.json',dict(protocol=w.digest(HERE/'protocol.json'),registry=w.digest(OUT/'registry.json'),
           learned=w.digest(OUT/'learned.json'),grid=w.digest(OUT/'grid.json'),literature=learn['selected_literature'],
           strongest_linear=min(costs,key=costs.get),validation_comparators=costs,
           validation_cross_gain=gains.to_dict(),nonlinear_considered=bool(gains.mean()>=5 and (gains>0).sum()>=2),
           upstream_reference=w.digest(fc.OUT/'reference.json'),upstream_online=w.digest(fc.OUT/'freeze.json')))
    print('frozen',gains.to_dict(),costs,flush=True)


if __name__=='__main__':run()
