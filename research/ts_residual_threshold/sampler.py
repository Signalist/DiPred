"""Frozen residual DDIM followed by an epsilon-stopped inverse problem at one fixed time."""
import math
import time
import torch
from research.diffusion_ts.model import coefficients, noise_state, sample, times
from research.revealed_residual_ts.model import noise_seed, noises


def physical_loss(past, measured_residual):
    return (past.double()-measured_residual.double()).square().flatten(1).mean(1)


def now(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return time.perf_counter()


class Level:
    def __init__(self, model, fields, known_s, clock, target, base):
        self.model, self.fields = model, fields
        self.known_s, self.clock = known_s, clock
        self.target, self.base = target, base

    def read(self, z):
        past, clean = self.model.net(self.known_s, z, self.fields, self.clock)
        return past*self.model.scale, clean*self.model.scale

    def read_selected(self,z,index):
        fields=tuple(x.index_select(0,index) for x in self.fields)
        past,clean=self.model.net(self.known_s.index_select(0,index),z,fields,self.clock.index_select(0,index))
        return past*self.model.scale,clean*self.model.scale


@torch.no_grad()
def start(model, history, previous_raw, current_raw, files, j, seed, fixed, low_time):
    """j is zero-based. The history residual first exists at j=1."""
    count, steps, gain = fixed['draws'], fixed['steps'], fixed['gain']
    last_time = times(steps)[-1]
    if j < 1 or not 0 < low_time < last_time:
        raise ValueError('Require revealed history and a positive time below the original endpoint')
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError('Freeze all TS parameters before issuing')
    if len(files)!=len(history) or history.shape!=previous_raw.shape or history.shape!=current_raw.shape:
        raise ValueError('Incompatible history and raw forecast batches')
    repeat = lambda x: x.repeat(count,1,1,1,1)
    fields = tuple(repeat(v) for v in model.conditions(history,current_raw))
    known = repeat(model.input(history,previous_raw))
    target = repeat(history-previous_raw)
    base = repeat(current_raw)
    pairs = [noises((1,*history.shape[1:]), noise_seed(f,j,d,seed))
             for d in range(count) for f in files]
    nh,nz = (torch.cat(v) for v in zip(*pairs))
    last = {}
    def denoise(known_s,z,unused,t):
        last['z'] = z.detach()
        return model.net(known_s,z,fields,t)
    fixed_clean, fixed_history = sample(denoise, known, base, nh,nz,steps,gain)
    old_t = base.new_full((len(base),), last_time)
    t = base.new_full((len(base),), low_time)
    c,s = coefficients(old_t)
    c_low,s_low = coefficients(t)
    # One ordinary DDIM transition from the *original* final state, reusing its x0.
    z = c_low*fixed_clean + s_low*((last['z']-c*fixed_clean)/s)
    level = Level(model,fields,noise_state(known,nh,c_low,s_low),t,target,base)
    return level,z.detach(),fixed_clean*model.scale,fixed_history*model.scale


def refine(level,z,epsilon,step,max_updates,max_backtracks,emit,trace,initial_readout=None):
    """Histories are physical residuals. emit receives the clean correction from the exact accepted call."""
    def publish(e,index,clean,past):
        emit(index,clean,past)
    def record(e,event,mask,loss,updates,alpha):
        trace(event,mask,loss,updates,alpha)
    return refine_thresholds(level,z,[epsilon],step,max_updates,max_backtracks,publish,record,
                             initial_readout)[epsilon]


def refine_thresholds(level,z,thresholds,step,max_updates,max_backtracks,emit,trace,initial_readout=None):
    """Archive each first crossing online; stricter thresholds continue from the same state."""
    thresholds=sorted(set(thresholds),reverse=True)
    if not thresholds or any(not math.isfinite(e) or e<0 for e in thresholds):
        raise ValueError('epsilon must be finite and nonnegative in squared physical velocity units')
    if not math.isfinite(step) or step<=0 or max_updates<0 or max_backtracks<0:
        raise ValueError('Invalid line-search budget')
    tick = now(z.device)
    n=len(z)
    with torch.no_grad():
        past,clean=level.read(z) if initial_readout is None else initial_readout
        loss=physical_loss(past,level.target)
    initial=loss.clone()
    waiting={e:torch.ones(n,dtype=torch.bool,device=z.device) for e in thresholds}
    active=waiting[min(thresholds)]
    updates=torch.zeros_like(active,dtype=torch.long)
    trials=torch.zeros_like(updates)
    rows={e:[None]*n for e in thresholds}

    def finish(mask,reason,cutoffs):
        # Snapshot the event before clearing a mask shared with the strictest run.
        match=mask.clone()
        elapsed=now(z.device)-tick
        for e in cutoffs:
            selected=waiting[e] & match
            index=selected.nonzero(as_tuple=True)[0]
            if not len(index):continue
            emit(e,index,clean[index],past[index])
            for i in index.tolist():
                rows[e][i]=dict(initial_history_mse=float(initial[i]),stop_history_mse=float(loss[i]),
                                updates=int(updates[i]),trials=int(trials[i]),reached=(reason=='reached'),
                                status=reason,refine_seconds=elapsed)
            waiting[e][selected]=False

    def record(event,mask,loss,updates,alpha):
        for e in thresholds:
            selected=waiting[e] & mask
            if selected.any():
                trace(e,event,selected,loss,updates,alpha)

    def stop():
        finite=(torch.isfinite(loss) & torch.isfinite(clean).flatten(1).all(1))
        finish(~finite,'nonfinite_readout',thresholds)
        for e in thresholds:
            finish(loss<=e,'reached',[e])
        finish(updates>=max_updates,'update_budget',thresholds)

    def read_selected(variable,idx):
        if hasattr(level,'read_selected'):
            return level.read_selected(variable,idx)
        history,clean=level.read(z.index_copy(0,idx,variable))
        return history.index_select(0,idx),clean.index_select(0,idx)

    @torch.enable_grad()
    def gradient_direction():
        idx=active.nonzero(as_tuple=True)[0]
        variable=z.index_select(0,idx).detach().requires_grad_(True)
        history,_=read_selected(variable,idx)
        obj=physical_loss(history,level.target.index_select(0,idx)).sum()
        g=torch.autograd.grad(obj,variable,allow_unused=True)[0] if obj.requires_grad else None
        if g is None:
            return None,None
        magnitude=g.double().square().flatten(1).mean(1).sqrt()
        dims=(-1,)+(1,)*(z.ndim-1)
        local=(g.double()/magnitude.clamp_min(1e-300).reshape(dims)).to(z.dtype)
        return (magnitude.new_zeros(n).index_copy_(0,idx,magnitude),
                torch.zeros_like(z).index_copy_(0,idx,local))

    @torch.no_grad()
    def proposal(alpha,pending,direction):
        idx=pending.nonzero(as_tuple=True)[0]
        proposed=z.index_select(0,idx)-alpha*direction.index_select(0,idx)
        hp,cp=read_selected(proposed,idx)
        lp=physical_loss(hp,level.target.index_select(0,idx))
        improve=torch.isfinite(lp) & (lp<loss.index_select(0,idx)) & torch.isfinite(cp).flatten(1).all(1)
        use=idx[improve]
        accept=torch.zeros_like(pending)
        accept[use]=True
        # Compute the entire next state before replacing any accepted field.
        return (accept,loss.index_copy(0,idx,lp),z.index_copy(0,use,proposed[improve]),
                loss.index_copy(0,use,lp[improve]),clean.index_copy(0,use,cp[improve]),
                past.index_copy(0,use,hp[improve]))

    def exhausted():
        if z.is_cuda:
            torch.cuda.empty_cache()
        record('resource_exhausted',active,loss,updates,None)
        finish(active,'resource_exhausted',thresholds)

    def attempt(operation,*args):
        try:
            return operation(*args)
        except torch.cuda.OutOfMemoryError:
            # Drop the failed forward's traceback and its tensors before archiving.
            return None

    record('initial',active,loss,updates,None)
    stop()
    while active.any():
        grad=attempt(gradient_direction)
        if grad is None:
            exhausted()
            break
        rms,direction=grad
        if rms is None:
            finish(active,'zero_gradient',thresholds)
            break
        finish(~torch.isfinite(rms),'nonfinite_gradient',thresholds)
        finish(rms==0,'zero_gradient',thresholds)
        pending=active.clone()
        for k in range(max_backtracks+1):
            if not pending.any():break
            alpha=math.ldexp(step,-k)
            trials+=pending.long()
            state=attempt(proposal,alpha,pending,direction)
            if state is None:
                exhausted()
                break
            accept,lp,z,loss,clean,past=state
            reject=pending & ~accept
            if reject.any():record('reject',reject,lp,updates,alpha)
            updates+=accept.long()
            if accept.any():record('accept',accept,loss,updates,alpha)
            pending &= ~accept
            stop()
            pending &= active
        finish(pending,'line_search_stalled',thresholds)
    return rows
