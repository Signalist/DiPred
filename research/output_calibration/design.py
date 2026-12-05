"""Physical-scale sufficient statistics for centered gains and frozen four-direction probes."""
import sys
from .data import *
from research.identified_state.train import restore
from research.identified_state.model import OutputLinear
from research.window_transfer.verify import fieldhash

MODES=('raw','center','project')
VEC=np.array([0,1,0,1,1,0,0.])
TRANS=np.eye(8);TRANS[:7,7]=VEC
INV=np.eye(8);INV[:7,7]=-VEC
PULL=INV.T@INV


def fields(role,name,seed):
    m,p=paths(role,name,seed);rows=pd.read_csv(m);rows=rows[rows.arm.isin(BASE)]
    a=np.memmap(p,dtype='f4',mode='r').reshape(-1,10,2,20,32,64)
    return rows,a


def files(role,seed):
    p=old.OUT/'scores' if role in OLD else OUT/'base'
    return sorted(f.name[:-7] for f in (p/role/str(seed)).glob('*.csv.gz'))


def gpu(a):return torch.from_numpy(np.array(a,copy=True)).to(w.DEVICE)


def flat(z):return w.flat(z)[0].reshape(2,200,-1)


def block(z):return w.blocked(z.reshape(1,2,200,32,64).float())


class Design:
    def __init__(self,args,ref,nets,with_probe=True):
        x,t=feature(args,ref);ff=w.flat(ref).transpose(1,2).flatten(2)
        shared=nets['linear'](x,t,ff);self.C=shared.c[0].double();self.ref=flat(ref).double()
        self.gate=nets['cosa'](x,t,ff).g[0].double() if 'cosa' in nets else None
        self.M=self.ref.mean(1)/SCALE
        self.V=self.ref/SCALE-self.M[:,None];self.closure=float((self.M-self.C[:,[1,3,4]].sum(1)).abs().max())
        self.G=self.ref.new_zeros(2,8,8);self.G[:,:7,:7]=self.C@self.C.transpose(1,2)/self.C.size(-1)
        self.G[:,7,7]=self.V.square().mean((1,2))
        self.probes={}
        if with_probe:
            f=nets['cross'](x,t,ff)
            a=f.a[0].reshape(2,-1,4).permute(0,2,1).double();t=f.t[0].T.double()
            raw=a[:,:,None]*t[None,:,:,None];center=raw-raw.mean(2,keepdim=True)
            dot=(center*self.V[:,None]).mean((2,3))/self.G[:,None,7,7].clamp_min(1e-25)
            self.probes=dict(raw=raw,center=center,project=center-dot[:,:,None,None]*self.V[:,None])

    def delta(self,z):
        static=(self.C*z[:,:7,None]).sum(1)
        return static[:,None]+self.V*z[:,7,None,None]

    def facts(self,truth):
        e=(flat(truth).double()-self.ref)/SCALE
        h=torch.cat([(self.C*e.mean(1)[:,None]).mean(-1),(self.V*e).mean((1,2))[:,None]],1)
        data=dict(G=self.G,h=h,e2=e.square().mean((1,2)),closure=self.closure)
        for mode,q in self.probes.items():
            d=q.flatten(2);cross=self.G.new_empty(2,4,8)
            cross[:,:,:7]=q.mean(2)@self.C.transpose(1,2)/self.C.size(-1)
            cross[:,:,7]=(q*self.V[:,None]).mean((2,3))
            data['DG'+mode]=(d@d.transpose(1,2)).mean(0)/d.size(-1)
            data['Dh'+mode]=(q*e[:,None]).mean((0,2,3));data['DX'+mode]=cross/2
        return {k:v.cpu().numpy() if torch.is_tensor(v) else v for k,v in data.items()}


def models(seed):
    return dict(linear=OutputLinear(False).to(w.DEVICE),cosa=restore('cosa',16,seed),cross=restore('cross',4,seed))


def issue_args(p):
    with np.load(p) as f:return tuple(gpu(f[k]) for k in ('H','B','old_B','old_R','valid','clock'))


@torch.no_grad()
def stats(role):
    arrays=[];index=[]
    for s in SEEDS:
        nets=models(s);names=files(role,s);assert names
        for name in names:
            rows,raw=fields(role,name,s)
            for k,frame in rows.groupby('k'):
                m=frame.set_index('arm');r=m.loc['map'];f=raw[int(r.offset)];assert fieldhash(f)==r.issued
                ref=gpu(f)[None];p=snap(role,name,k);args=issue_args(p)
                assert w.digest(p)==r.snapshot
                allow_probe=role!='final' or w.read_json(OUT/'freeze.json')['probe']
                design=Design(args,ref,nets,allow_probe);truth=gpu(np.load(p.with_name(str(k)+'-label.npy')))
                vals=design.facts(truth)
                for a in BASE:
                    z=gpu(raw[int(m.loc[a].offset)])[None];vals['mse_'+a]=float((flat(z).double()-flat(truth)).square().mean())
                arrays.append(vals);index.append(dict(seed=s,file=name,role=role,cohort=r.cohort,k=k))
    folder=OUT/'stats';folder.mkdir(exist_ok=True)
    pd.DataFrame(index).to_csv(folder/(role+'.csv.gz'),index=False)
    np.savez_compressed(folder/(role+'.npz'),**{k:np.stack([v[k] for v in arrays]) for k in arrays[0]})
    print('sufficient statistics',role,len(index),flush=True)


if __name__=='__main__':
    w.setup()
    for r in sys.argv[1:]:stats(r)
