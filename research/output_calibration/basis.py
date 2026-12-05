"""Independent dense least-squares, both metrics of the change of basis, and target interventions."""
from .design import *
from .estimate import solve,precision


@torch.no_grad()
def check():
    rows=[];rng=np.random.default_rng(735)
    for seed in SEEDS:
        role='selection';name=files(role,seed)[0];m,raw=fields(role,name,seed);nets=models(seed)
        for k in (0,1,2):
            p=snap(role,name,k);args=issue_args(p);ref=gpu(raw[int(m[(m.k==k)&(m.arm=='map')].iloc[0].offset)])[None]
            d=Design(args,ref,nets);truth=gpu(np.load(p.with_name(str(k)+'-label.npy')))
            fact=d.facts(truth);e=((flat(truth).double()-d.ref)/SCALE).cpu().numpy()
            c=d.C.cpu().numpy();f=(d.ref/SCALE).cpu().numpy();v=d.V.cpu().numpy()
            proj=fact['DXproject'];assert abs(proj).max()<2e-10
            before=solve(fact['G'],fact['h'],precision(.1,.1));alt=d.facts(truth+.007)
            after=solve(alt['G'],alt['h'],precision(.1,.1));assert abs(after-before).max()>1e-4
            for ch in (0,1):
                sites=np.linspace(0,2047,128).astype(int)
                Xs=np.broadcast_to(c[ch][:,sites].T[None],(200,128,7))
                X=np.concatenate((Xs,f[ch][:,sites,None]),axis=2).reshape(-1,8)
                Y=np.concatenate((Xs,v[ch][:,sites,None]),axis=2).reshape(-1,8)
                target=e[ch][:,sites].flatten();beta=rng.normal(size=8);gamma=TRANS@beta
                p0=np.linalg.lstsq(X,target,rcond=1e-9)[0];p1=np.linalg.lstsq(Y,target,rcond=1e-9)[0]
                equal=float(abs(X@p0-Y@p1).max());identity=float(abs(X@beta-Y@gamma).max())
                lam=.1/8;go=X.T@X/len(X);gn=Y.T@Y/len(Y)
                def ridge(A,b,P):
                    ch=np.linalg.cholesky(A+lam*P);return np.linalg.solve(ch.T,np.linalg.solve(ch,b))
                zo=ridge(go,X.T@target/len(X),np.eye(8));zn=ridge(gn,Y.T@target/len(Y),PULL)
                mismatch=float(abs(X@zo-Y@zn).max())
                penalty=abs(beta@beta-gamma@PULL@gamma)
                assert identity*SCALE<1e-6 and equal*SCALE<1e-6 and mismatch*SCALE<1e-6 and penalty<1e-11
                rows.append(dict(seed=seed,file=name,k=k,ch=ch,sites=len(sites),leads=200,rank_old=np.linalg.matrix_rank(X),
                    rank_new=np.linalg.matrix_rank(Y),unregularized_max=equal*SCALE,response_max=identity*SCALE,
                    transported_max=mismatch*SCALE,penalty_error=penalty,project_overlap=max(abs(proj.flatten())),
                    alternative_label_state_change=abs(after-before).max()))
    pd.DataFrame(rows).to_csv(OUT/'basis-tests.csv',index=False);print('dense change-of-basis and causal checks',len(rows),flush=True)


if __name__=='__main__':w.setup();check()
