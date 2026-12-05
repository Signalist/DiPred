"""Physical, issue-before-read replay of the three diagnostic probes on train/validation only."""
from .probe import *
from .score import string,NEW


@torch.no_grad()
def run(role):
    lock=w.read_json(OUT/'freeze.json');arm=lock['Flin']
    if role not in TRAIN+VALID and not lock['probe']:
        raise ValueError('Frozen validation gate limits this probe to training and validation roles')
    for seed in SEEDS:
        nets=models(seed);folder=CACHE/'probes'/role/str(seed);folder.mkdir(parents=True,exist_ok=True)
        out=OUT/'probes'/role/str(seed);out.mkdir(parents=True,exist_ok=True)
        for name in files(role,seed):
            m0,orig=fields(role,name,seed);src=OUT/'scores'/role/str(seed)/(name+'.csv.gz')
            m=pd.read_csv(src);actual=np.memmap(CACHE/'issued'/role/str(seed)/(name+'.f32'),mode='r',dtype='f4').reshape(-1,10,2,20,32,64)
            states={tag:np.zeros(4) for tag in MODES};rows=[];leads=[]
            final=folder/(name+'.f32');tmp=final.with_suffix('.partial')
            if all(p.exists() for p in (out/(name+'.npz'),out/(name+'.csv.gz'),final)):continue
            with tmp.open('wb') as sink:
                for k,group in m.groupby('k'):
                    p=snap(role,name,k);args=issue_args(p);sub=group.set_index('arm')
                    ref=gpu(orig[int(sub.loc['map'].offset)])[None];fl=gpu((actual if arm in NEW else orig)[int(sub.loc[arm].offset)])[None]
                    d=Design(args,ref,nets);base=flat(fl).double();fore={}
                    for mode,q in d.probes.items():
                        v=block(base+SCALE*torch.einsum('crtx,r->ctx',q,gpu(states[mode])))
                        off=sink.tell()//(v.numel()*4);cpu=v[0].cpu().contiguous();sink.write(cpu.numpy().tobytes())
                        rows.append(dict(file=name,cohort=sub.loc['map'].cohort,k=k,seed=seed,mode=mode,offset=off,labels_before=k*200,
                            snapshot=sub.loc['map'].snapshot,Flin=sub.loc[arm].issued,issued=w.array_hash(cpu),z_before=string(states[mode])))
                        fore[mode]=flat(v).double()
                    sink.flush()
                    y=flat(gpu(np.load(p.with_name(str(k)+'-label.npy')))).double();e=(y-base)/SCALE
                    for j,(mode,q) in enumerate(d.probes.items()):
                        l=(fore[mode]-y).square().mean(-1);leads.append(l.cpu().numpy());flatq=q.flatten(2)
                        g=(flatq@flatq.transpose(1,2)).mean(0)/flatq.size(-1);h=(q*e[:,None]).mean((0,2,3))
                        L=torch.linalg.cholesky(g+torch.eye(4,device=g.device)*.025)
                        states[mode]=torch.cholesky_solve(h[:,None],L)[:,0].cpu().numpy()
                        rows[-3+j].update(z_after=string(states[mode]),mse=float(l.mean()),flin_mse=float((base-y).square().mean()))
            publish_field(tmp,final)
            pd.DataFrame(rows).to_csv(out/(name+'.csv.gz'),index=False);np.savez_compressed(out/(name+'.npz'),lead=np.stack(leads))
        print('probe replay',role,seed,flush=True)


if __name__=='__main__':
    w.setup()
    for r in sys.argv[1:]:run(r)
