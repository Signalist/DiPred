"""Verify chronology, original conditions, independent solves and physical lead reductions."""
import sys
from .probe import *
from .score import NEW
from .calibrator import Calibrator


def readz(s):return np.fromstring(s,sep=' ').reshape(2,8)


@torch.no_grad()
def main(role):
    lock=w.read_json(OUT/'freeze.json');m0,a=read((role,));lookup={(r.file,r.seed,r.k):i for i,r in m0.iterrows()}
    (hs,bs,ys),ids,_,times=stream(role);source={(v[0],v[2]//200):i for i,v in enumerate(ids)}
    count=0;lead_count=0;api=0;peak=0.;h0=[];max_replay=0.
    for s in SEEDS:
        for fidx,name in enumerate(files(role,s)):
            path=OUT/'scores'/role/str(s)/(name+'.csv.gz');m=pd.read_csv(path);up,arch=fields(role,name,s)
            raw=np.memmap(CACHE/'issued'/role/str(s)/(name+'.f32'),mode='r',dtype='f4').reshape(-1,10,2,20,32,64)
            hsh=[fieldhash(v) for v in raw]
            with np.load(path.with_name(name+'.npz')) as npz:part=npz['parts'];lead=npz['lead']
            np.testing.assert_allclose(part[...,2]+part[...,3],part[...,0],rtol=1e-8,atol=2e-13)
            current={n:np.zeros((2,8)) for n in NEW};mom={}
            helper=Calibrator('prior',s)
            for k,group in m.groupby('k'):
                i=source[name,k];ind=lookup[name,s,k];g,h=a['G'][ind],a['h'][ind]
                q=group.set_index('arm');assert len(group)==len(BASE+NEW) and set(q.index)==set(BASE+NEW)
                p=snap(role,name,k);snapsha=w.digest(p);args=issue_args(p);hh,bb,ob,orr,valid,clock=args
                assert torch.equal(hh[0],hs[i]) and torch.equal(bb[0],bs[i])
                assert bool(valid)==bool(k) and abs(float(clock[0,1])-float(times[i]))<2e-6
                if k:
                    pre=source[name,k-1];assert torch.equal(hh[0],ys[pre,-1]) and torch.equal(ob[0],bs[pre])
                    assert torch.equal(orr[0],ys[pre]-bs[pre]) and abs(float(clock[0,1]-clock[0,0])-4)<2e-5
                else:
                    assert not orr.any() and not ob.any()
                    if s==42:h0.append(w.gpu_hash(hh[0]))
                ref=gpu(arch[int(q.loc['map'].offset)])[None]
                if fidx==0:
                    issued=helper.issue(args,ref);assert w.gpu_hash(issued[0])==q.loc['prior'].issued
                    try:helper.issue(args,ref);raise AssertionError('double issue accepted')
                    except RuntimeError:pass
                    try:helper.reveal(issued[:,:1]);raise AssertionError('partial reveal accepted')
                    except ValueError:pass
                    if k==0:
                        alt=Calibrator('prior',s);assert torch.equal(alt.issue(args,ref),issued)
                    api+=1
                y=np.load(p.with_name(str(k)+'-label.npy'))[0];np.testing.assert_array_equal(y,ys[i].cpu().numpy())
                if fidx==0:
                    new=helper.reveal(gpu(y)[None]);np.testing.assert_allclose(new,readz(q.loc['prior'].z_after),atol=1e-11)
                    if k==0:assert abs(alt.reveal(gpu(y)[None]+.007)-new).max()>1e-5
                for row in group.itertuples():
                    assert row.labels_before==k*200 and row.snapshot==snapsha and abs(row.issue-float(times[i]))<2e-6
                    if row.arm in BASE:
                        v=arch[row.offset];assert fieldhash(v)==row.issued==up[(up.k==k)&(up.arm==row.arm)].iloc[0].issued
                    else:
                        v=raw[row.offset];assert hsh[row.offset]==row.issued
                        if k==0:assert row.issued==q.loc['map'].issued
                        np.testing.assert_allclose(readz(row.z_before),current[row.arm],rtol=1e-9,atol=1e-10)
                        diag,ret,kind=config(row.arm,lock,s);alpha=np.array([ret[0]]*7+[ret[1]])
                        gg,hh0=(g,h) if not k else (alpha*mom[row.arm][0]+(1-alpha)*g,alpha*mom[row.arm][1]+(1-alpha)*h)
                        pen=.1*PULL/8 if kind=='transported' else np.eye(8)*diag[:,None,:]/8
                        zz=np.linalg.solve(gg+pen,hh0[...,None])[...,0]
                        if kind=='mean':zz[:,7]=0.
                        if kind=='gain':zz[:,:7]=0.
                        np.testing.assert_allclose(zz,readz(row.z_after),rtol=1e-9,atol=1e-10)
                        current[row.arm]=zz;mom[row.arm]=(gg,hh0)
                    # Recompute all 200 u/v MSEs directly from original float32 arrays.
                    err=np.subtract(v,y,dtype='f8');mm=np.einsum('bctxy,bctxy->cbt',err,err).reshape(2,200)/2048
                    np.testing.assert_allclose(mm,lead[row.Index,:,:,0],rtol=1e-10,atol=2e-14)
                    for j in (0,199,(row.Index*29+s)%200):
                        curr=err[j//20,:,j%20];prev=err[(j-1)//20,:,(j-1)%20] if j else 0
                        np.testing.assert_allclose(np.square(curr-prev).mean((1,2)),lead[row.Index,:,j,2],rtol=1e-9,atol=1e-13)
                    if row.arm=='transported':
                        lin=arch[int(q.loc['linear'].offset)]
                        diff=np.subtract(v,lin,dtype='f8')
                        peak=max(peak,float(np.abs(diff).max()))
                        delta=100*abs(mm.mean()-(np.subtract(lin,y,dtype='f8')**2).mean())/a['mse_map'][ind]
                        max_replay=max(max_replay,float(delta))
                    count+=1;lead_count+=400
    w.save_json(OUT/('audit-'+role+'.json'),dict(records=count,channel_leads=lead_count,api_issues=api,
                max_old_vs_transported_field=peak,max_old_vs_transported_map_pp=max_replay,initial=h0))
    print('verified',role,count,lead_count,flush=True)


if __name__=='__main__':
    w.setup()
    for r in sys.argv[1:]:main(r)
