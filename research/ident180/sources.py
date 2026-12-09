"""Register numerical companion trajectories from metadata and decode only after model lock."""
import sys
import pyarrow as pa
from torch.nn import functional as F
from .common import *

def register():
    usage=ROOT/'Corrector-no-gt/complement/results/prior_workspace_usage.csv'
    history=ROOT/'Corrector-no-gt/wake_audit/results/record_history.csv'
    a=pd.read_csv(usage);b=pd.read_csv(history)
    previous=load(ROOT/'research/feedback_identification/eval_protocol/manifest.json')['files']
    old=load(ROOT/'research/protocol180/eval_protocol/episodes.json')
    selected=[];audit={}
    for dom in ('cylinder','controlled_cylinder'):
        known=set(a[(a.domain==dom)&(a.kind=='numerical')].file)|set(b[(b.domain==dom)&(b.kind=='numerical')].file)
        target_conditions={r['file'][len(dom)+1:] for r in old if r['domain']==dom}
        known_real={r['name'][len(dom)+1:] for r in previous if r['domain']==dom}
        candidates=[]
        for shard in sorted((ARCHIVE/dom/'hf_dataset/numerical').glob('*.arrow')):
            with pa.memory_map(str(shard)) as fd:
                reader=pa.ipc.open_stream(fd,options=pa.ipc.IpcReadOptions(included_fields=[0,3,4,5,13]))
                for j,block in enumerate(reader):
                    for i,name in enumerate(block['sim_id'].to_pylist()):
                        if name in known|target_conditions|known_real:continue
                        t=np.frombuffer(block['t'][i].as_buffer(),'<f8')
                        stride=round(.02/np.median(np.diff(t)))
                        if stride<1 or not np.allclose(np.diff(t)*stride,.02) or len(t[::stride])<400:continue
                        candidates.append(dict(file=name,shard=shard.name,batch=j,row=i,stride=stride,
                            dims=[block[c][i].as_py() for c in ('shape_t','shape_h','shape_w')],t0=float(t[0])))
        unique=sorted(candidates,key=lambda r:sha((dom+'-ident180-'+r['file']).encode()))
        assert len(unique)>=4,(dom,len(unique))
        for r in unique[:4]:
            for start in (0,200):
                selected.append(dict(**{k:v for k,v in r.items() if k!='file'},file='sim-'+dom+'-'+r['file'],
                    sim_id=r['file'],domain=dom,stage='numerical',start=start,dt=.02,issue_time=r['t0']+(start+19)*.02))
        audit[dom]=dict(available_candidates=len(unique),prior_numerical=len(known),prior_protocol_and_study_real=len(known_real),
            old_real_usage=a[(a.domain==dom)&(a.kind=='real')].groupby('evaluated').size().to_dict())
    save(HERE/'protocol/numerical.json',dict(selection='first four per domain by SHA of domain, ident180 and file; two disjoint starts',
        episodes=selected,audit=audit,inventories={str(x.relative_to(ROOT)):digest(x) for x in (usage,history)},
        interpretation='Prospective numerical trajectories. Same named real conditions excluded for current and immediate upstream panels. Broader historic real or numerical corpus use may remain; distinct measurement modality, no new historical-domain evidence.'))

def decode():
    assert (HERE/'protocol/seal.json').exists()
    out=[]
    for r in rows('numerical'):
        d=CACHE/'external'/r['file']/str(r['start']);d.mkdir(exist_ok=True,parents=True)
        path=ARCHIVE/r['domain']/'hf_dataset/numerical'/r['shard']
        with pa.memory_map(str(path)) as fd:
            reader=pa.ipc.open_stream(fd,options=pa.ipc.IpcReadOptions(included_fields=[0,1,2,7,10,13]))
            for _ in range(r['batch']+1):bb=reader.read_next_batch()
            i=r['row'];assert bb['sim_id'][i].as_py()==r['sim_id']
            t=np.frombuffer(bb['t'][i].as_buffer(),'<f8')[::r['stride']]
            assert np.allclose(np.diff(t),.02)
            xy=np.stack([np.frombuffer(bb[c][i].as_buffer(),'<f8').reshape(r['dims'][1:]) for c in ('x','y')])
            assert np.isfinite(xy).all() and all(np.ptp(q)>0 for q in xy)
            uv=np.stack([np.frombuffer(bb[c][i].as_buffer(),'<f4').reshape(r['dims'])[::r['stride']][r['start']:r['start']+200] for c in ('u','v')],1)
            field=F.interpolate(torch.from_numpy(uv),size=(32,64),mode='area').numpy()
        assert field.shape==(200,2,32,64) and np.isfinite(field).all()
        tags=[]
        for k,x in enumerate(np.split(field,10)):
            name='h' if k==0 else 'y'+str(k-1);p=d/(name+'.npy')
            np.save(p,x.transpose(1,0,2,3)[None].copy());tags.append(digest(p))
        save(d/'hashes.json',tags)
        out.append(dict(file=r['file'],start=r['start'],hashes=tags,xy_sha=sha(xy.tobytes()),
                        bounds=[[float(v.min()),float(v.max())] for v in xy],geometry=r['domain'],components=['u','v'],dt=.02,area=[32,64]))
    save(RESULTS/'numerical-fields.json',out)

class External:
    def __init__(self,r):
        self.dir=CACHE/'external'/r['file']/str(r['start']);self.tags=load(self.dir/'hashes.json')
        self.h=self.read('h',0)
    def read(self,name,k):
        p=self.dir/(name+'.npy');assert digest(p)==self.tags[k]
        return torch.from_numpy(np.load(p)).cuda()
    def label(self,k):return self.read('y'+str(k),k+1)

if __name__=='__main__':{'register':register,'decode':decode}[sys.argv[1]]()
