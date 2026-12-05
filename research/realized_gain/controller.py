"""The issue interface accepts current disagreements and observations. Alignment is reveal-only."""
import numpy as np
from scipy.special import softmax
from .common import best

MODES=("flow","history","flow_Q","history_Q","both")
def subsets(flow,hist,dis):
    return dict(flow=flow,history=hist,flow_Q=np.r_[flow,dis],history_Q=np.r_[hist,dis],
                both=np.r_[flow,hist,dis])

class History:
    def __init__(self,unit):
        self.unit=unit
        self.n=0;self.total=np.zeros(7);self.last=np.zeros(7)
        self.good=np.zeros(2);self.pending=None
        self.sum_q=np.zeros((2,2));self.sum_a=np.zeros(2)

    def issue(self,flow,q):
        if self.pending is not None:raise RuntimeError("pending issue")
        self.pending=np.array(q,copy=True)
        hist=np.r_[np.log1p(self.n),self.last,self.total/max(1,self.n),self.good/max(1,self.n)]
        g=q/self.unit
        dis=np.r_[np.log1p(g.diagonal()),g[0,1]/max(1e-12,np.sqrt(max(0,g[0,0]*g[1,1])))]
        return subsets(flow,hist,dis)

    def reveal(self,a):
        if self.pending is None:raise RuntimeError("no issued forecast")
        q=self.pending;self.pending=None
        net=a-q.diagonal()
        self.last=np.arcsinh(np.r_[net,a,q[0,0],q[0,1],q[1,1]]/self.unit)
        self.total+=self.last
        self.good+=net>0;self.n+=1;self.sum_q+=q;self.sum_a+=a

def learned(f,model):
    x=np.tanh((f-np.asarray(model["mu"]))/model["sd"])
    x=np.r_[1.,x]
    w=softmax(np.r_[0,x@np.array(model["coef"])])[1:]
    return w,x@np.array(model["probe"])

class Control:
    def __init__(self,lock):
        self.lock=lock;self.h=History(lock["unit"])
        self.logit=np.zeros(3);self.mix=None

    def issue(self,flow,q):
        x=self.h.issue(flow,q)
        l=self.lock
        self.mix=softmax(self.logit)
        w=dict(P0=[0.,0.],P1=[1.,0.],P2=[0.,1.],fixed=l["fixed"],scale=[l["scale"],0.],
               uniform=[1/3,1/3],boa=self.mix[1:])
        # Prefix stacking uses all past cross terms; the prior is a pseudo-ridge toward equal weights.
        strength=l["stack_ridge"]*l["unit"]
        w["stack"]=best(self.h.sum_a+2*strength*np.ones(2)/3,self.h.sum_q+strength*np.eye(2))
        self.pred={}
        for k,model in l["models"].items():
            w[k],self.pred[k]=learned(x[k],model)
        if "both" in l["models"]:
            # Same frozen controller and clock; hold mature-feedback inputs at reset.
            hist=np.zeros_like(x["history"]);hist[0]=x["history"][0]
            no_feedback=x["both"].copy()
            no_feedback[len(flow):len(flow)+len(hist)]=hist
            w["both_no_feedback"],_=learned(no_feedback,l["models"]["both"])
        return {k:np.asarray(v) for k,v in w.items()}

    def reveal(self,a):
        if self.h.pending is None:raise RuntimeError("no issue")
        excess=np.r_[0.,self.h.pending.diagonal()-a]/self.lock["unit"]
        z=self.lock["eta"]*(excess-self.mix@excess)
        self.logit=self.lock["discount"]*self.logit-z-z*z
        self.logit-=self.logit.max()
        self.h.reveal(a)
