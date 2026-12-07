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
    if not math.isfinite(epsilon) or epsilon<0:
        raise ValueError('epsilon must be finite and nonnegative in squared physical velocity units')
    if not math.isfinite(step) or step<=0 or max_updates<0 or max_backtracks<0:
        raise ValueError('Invalid line-search budget')
    tick = now(z.device)
    n=len(z)
    shape=(n,)+(1,)*(z.ndim-1)
    with torch.no_grad():
        past,clean=level.read(z) if initial_readout is None else initial_readout
        loss=physical_loss(past,level.target)
    initial=loss.clone()
    active=torch.ones(n,dtype=torch.bool,device=z.device)
    updates=torch.zeros_like(active,dtype=torch.long)
    trials=torch.zeros_like(updates)
    rows=[None]*n

    def finish(mask,reason):
        mask=active & mask
        if not mask.any():return
        index=mask.nonzero(as_tuple=True)[0]
        elapsed=now(z.device)-tick
        # Persist before any later gradient or future observation. All cases
        # retain their last accepted field, including resource/stall failures.
        emit(index,clean[index],past[index])
        for i in index.tolist():
            rows[i]=dict(initial_history_mse=float(initial[i]),stop_history_mse=float(loss[i]),
                         updates=int(updates[i]),trials=int(trials[i]),reached=(reason=='reached'),
                         status=reason,refine_seconds=elapsed)
        active[mask]=False

    def stop():
        finite=(torch.isfinite(loss) & torch.isfinite(clean).flatten(1).all(1))
        finish(~finite,'nonfinite_readout')
        finish(loss<=epsilon,'reached')
        finish(updates>=max_updates,'update_budget')

    @torch.enable_grad()
    def gradient_direction():
        variable=z.detach().requires_grad_(True)
        history,_=level.read(variable)
        obj=physical_loss(history,level.target)[active].sum()
        g=torch.autograd.grad(obj,variable,allow_unused=True)[0] if obj.requires_grad else None
        if g is None:
            return None,None
        rms=g.double().square().flatten(1).mean(1).sqrt()
        direction=(g.double()/rms.clamp_min(1e-300).reshape(shape)).to(z.dtype)
        return rms,direction

    @torch.no_grad()
    def proposal(alpha,pending,direction):
        proposed=torch.where(pending.reshape(shape),z-alpha*direction,z)
        hp,cp=level.read(proposed)
        lp=physical_loss(hp,level.target)
        accept=pending & torch.isfinite(lp) & (lp<loss) & torch.isfinite(cp).flatten(1).all(1)
        mask=accept.reshape(shape)
        # Compute the entire next state before replacing any accepted field.
        return (accept,lp,torch.where(mask,proposed,z),torch.where(accept,lp,loss),
                torch.where(mask,cp,clean),torch.where(mask,hp,past))

    def exhausted():
        if z.is_cuda:
            torch.cuda.empty_cache()
        trace('resource_exhausted',active,loss,updates,None)
        finish(active,'resource_exhausted')

    def attempt(operation,*args):
        try:
            return operation(*args)
        except torch.cuda.OutOfMemoryError:
            # Drop the failed forward's traceback and its tensors before archiving.
            return None

    trace('initial',active,loss,updates,None)
    stop()
    while active.any():
        grad=attempt(gradient_direction)
        if grad is None:
            exhausted()
            break
        rms,direction=grad
        if rms is None:
            finish(active,'zero_gradient')
            break
        finish(~torch.isfinite(rms),'nonfinite_gradient')
        finish(rms==0,'zero_gradient')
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
            if reject.any():trace('reject',reject,lp,updates,alpha)
            updates+=accept.long()
            if accept.any():trace('accept',accept,loss,updates,alpha)
            pending &= ~accept
            stop()
            pending &= active
        finish(pending,'line_search_stalled')
    return rows
