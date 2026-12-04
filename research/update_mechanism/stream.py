"""Predict and reveal are separate operations. All support fits start at the locked source weights."""
import torch
from .common import SETS,AGE,COUNT,indices,design,moments,fit,improve,scale_step,columns

class Stream:
    def __init__(self,m,lock,site=None,confirm=False):
        self.m=m;self.lam=lock["ridge"];self.arm=lock["meta_arm"]
        self.sets=AGE+["prefix_all","span4","span13"] if confirm else SETS
        self.extra=[] if confirm else ["support_trained","query_trained"]
        self.site=site
        self.names=["source_fixed","single"]+self.sets+self.extra
        self.alpha={k:torch.as_tensor(v,device=m["w"].device,dtype=m["w"].dtype) for k,v in lock["alpha"].items()}
        self.last_error=None;self.archive=[];self.pending=False
        self.zero=torch.zeros_like(m["w"]);self.last_weights={};self.single=self.zero
        self.field_sum=None

    @property
    def methods(self):
        return self.names+(["site_field","site_field_map"] if self.site is not None else [])

    def issue(self,h,b,p):
        if self.pending:raise RuntimeError("Reveal outstanding issue first")
        self.pending=True;self.p=p
        if self.last_error is None:return {k:p for k in self.methods}
        self.x=design(self.m,h,b,p,self.last_error)[0]
        self.w={"source_fixed":self.zero,"single":self.single}
        n=len(self.archive)
        gs=torch.stack(self.archive) if n else None
        self.support={};self.ix={}
        for k in self.sets:
            ix=indices(k,n);self.ix[k]=ix
            s=gs[ix].mean(0) if ix else None
            self.support[k]=s
            self.w[k]=fit(s,self.lam) if ix else self.zero
        for k in self.extra:
            self.w[k]=scale_step(self.w[self.arm],self.alpha[k.split("_")[0]])
            self.support[k]=self.support[self.arm];self.ix[k]=self.ix[self.arm]
        self.ix["single"]=[n-1] if n else []
        self.support["single"]=self.archive[-1] if n else None
        self.ix["source_fixed"]=[];self.support["source_fixed"]=None
        self.delta={k:self.x@(self.m["w"]+w) for k,w in self.w.items()}
        if self.site is not None:
            avg=self.field_sum/(10+n) if n else torch.zeros_like(self.delta["source_fixed"])
            self.delta.update(site_field=avg,site_field_map=avg@self.site)
        return {k:p+d.reshape(32,64,2,20).permute(2,3,0,1)[None].float() for k,d in self.delta.items()}

    def reveal(self,y):
        if not self.pending:raise RuntimeError("Issue a prediction first")
        self.pending=False
        e=y-self.p
        if self.last_error is None:
            self.last_error=e
            return []
        target=columns(e)[0].double()
        g=moments(self.x,target,self.m["w"])
        raw_query=g[84:,84:].trace()/40
        result=[]
        for k,w in self.w.items():
            prev=self.last_weights.get(k,self.zero)
            change=w-prev
            s=self.support[k];ix=self.ix[k]
            query_gain=improve(g,w)
            rec=dict(arm=k,count=len(ix),support_windows=" ".join(str(i+2) for i in ix),
                mean_age=sum(len(self.archive)-i for i in ix)/len(ix) if ix else None,
                query_loss=float(raw_query-query_gain),query_gain=float(query_gain),
                last_change_next=float(query_gain-improve(g,prev)),param_norm=float(w.norm()),
                param_change=float(change.norm()),weight_cosine=float(torch.nn.functional.cosine_similarity(
                    w.flatten(),prev.flatten(),dim=0)) if w.norm()*prev.norm()>0 else None)
            if s is not None:
                rec.update(support_loss=float(s[84:,84:].trace()/40-improve(s,w)),
                    support_gain=float(improve(s,w)),last_change_support=float(improve(s,w)-improve(s,prev)),
                    last_change_last_sample=float(improve(self.archive[-1],w)-improve(self.archive[-1],prev)),
                    design_drift=float((s[:84,:84]-g[:84,:84]).norm()/g[:84,:84].norm()),
                    gradient_alignment=float(torch.nn.functional.cosine_similarity(s[:84,84:].flatten(),g[:84,84:].flatten(),dim=0)))
                if len(ix)>1:
                    gradients=torch.stack([self.archive[i][:84,84:].flatten() for i in ix])
                    units=torch.nn.functional.normalize(gradients,dim=1)
                    rec["support_gradient_cosine"]=float(((units@units.T).sum()-len(ix))/(len(ix)*(len(ix)-1)))
            if k=="span4" and "span4_alt" in self.w and ix:
                rec["matched_subset_prediction_variance"]=float((self.x@(w-self.w["span4_alt"])).square().mean()/2)
            result.append(rec)
        self.last_weights=self.w.copy()
        # Damped incremental update on the current revealed pair, in its ORIGINAL design.
        cross=g[:84,84:]-g[:84,:84]@self.single
        eye=torch.eye(84,device=g.device,dtype=g.dtype)
        self.single=self.single+.1*torch.linalg.solve(g[:84,:84]+eye,cross)
        self.archive.append(g);self.last_error=e
        if self.site is not None:self.field_sum=target if self.field_sum is None else self.field_sum+target
        return result
