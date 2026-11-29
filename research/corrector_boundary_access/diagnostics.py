"""Measure boundary geometry, objective pull and model use of causal history."""
from collections import defaultdict

import torch

from research.corrector_cross_window_spacetime.loss import boundary_differences
from research.corrector_residual_optimization.fit import track_weights
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_transfer_diagnosis.development import keyed_table

from .loss import BOUNDARIES, flow_offsets, loss_values
from .model import design, historical_residual
from .protocol import OUT, PROBES


def probe_gradients(net, data, design_tensor, history, scale, schedule):
    rows=[]
    params=tuple(net.parameters())
    for ident in PROBES:
        ix=schedule[ident].to(design_tensor.device)
        r=net(design_tensor[ix])
        y=(data.y[ix]-data.p[ix])/scale
        h=(history[ix]/scale).float()
        offsets=flow_offsets(data.p[ix],data.x[ix],scale)
        weights=dict(zip(BOUNDARIES,(1/19,1/18,1/18)))
        losses=loss_values(r,y,h,weights,offsets)
        output=[]; parameter=[]
        for key in ("mse",*BOUNDARIES):
            value=losses[key]*weights.get(key,1)
            gradients=torch.autograd.grad(value,(r,*params),retain_graph=True)
            output.append(gradients[0][:,:,:2].norm().detach())
            parameter.append(torch.cat([v.flatten() for v in gradients[1:]]).detach())
        for j,name in enumerate(("MSE","RV","RA","FLOW-A")):
            p=parameter[j]
            cosine=torch.nn.functional.cosine_similarity(p,parameter[0],dim=0,eps=1e-12)
            row=dict(probe=ident,term=name,output_first2=float(output[j]),output_mse_first2=float(output[0]),
                     parameter=float(p.norm()),parameter_mse=float(parameter[0].norm()),parameter_cosine=float(cosine))
            assert all(torch.isfinite(torch.tensor(value)) for value in row.values() if isinstance(value,float))
            rows.append(row)
    return rows


def calibrate(rows):
    result={}
    for name in ("RV","RA","FLOW-A"):
        subset=[r for r in rows if r["term"]==name]
        assert len(subset)==8
        gm=sum(r["output_mse_first2"] for r in subset)/8
        gb=sum(r["output_first2"] for r in subset)/8
        assert gm>0
        raw=.1*gm/(gb+1e-12)
        mu=min(1.,max(1e-6,raw)) if gb>1e-12 else 1e-6
        result[name]=dict(mu=mu, raw=raw, bounded=raw!=mu, output_mse_first2=gm,
                          output_boundary_first2=gb, legacy_ratio=gb/gm, calibrated_ratio=mu*gb/gm)
    atomic_json(OUT/"boundary_calibration.json",dict(scope="train",step=1000, rho=.1, probes=list(PROBES), terms=result))
    return {key:row["mu"] for key,row in result.items()}


def free_output(target, anchors, operator, strength):
    """Solve the registered two-frame objective with full-window MSE weight 1/20."""
    matrix=target.new_tensor(operator)
    coef=target.new_tensor(strength)
    rhs=target/20+torch.einsum('ij,i,bcixy->bcjxy',matrix,coef,anchors)
    system=torch.eye(2,device=target.device,dtype=target.dtype)/20+matrix.T@(coef[:,None]*matrix)
    solution=torch.einsum('ij,bcjxy->bcixy',torch.linalg.inv(system),rhs)
    assert torch.allclose(torch.einsum('ij,bcjxy->bcixy',system,solution),rhs,atol=1e-11,rtol=1e-11)
    return solution


@torch.inference_mode()
def bias(data, scale, mu, scope):
    native,obs,truth,prev=(a.double() for a in (data.p,data.x,data.y,data.previous_p))
    y=(truth-native)/scale
    h=(obs-prev)/scale
    p19,p20=prev[:, :, -2:].unbind(dim=2)
    p1,p2=native[:, :, :2].unbind(dim=2)
    w19,w20=obs[:, :, -2:].unbind(dim=2)
    y1,y2=y[:, :, :2].unbind(dim=2)
    f1,f2=flow_offsets(native,obs,scale).unbind(dim=2)
    v,a1,a2=boundary_differences(y,h)
    assert torch.allclose(a1+(p1-2*p20+p19)/scale,y1+f1,atol=1e-12,rtol=0)
    assert torch.allclose(a2+(p2-2*p1+p20)/scale,y2-2*y1+f2,atol=1e-12,rtol=0)
    assert torch.allclose(v*scale,(truth[:,:,0]-w20)-(p1-p20),atol=1e-12,rtol=0)
    weights=track_weights(data)
    def pooled(field):
        return float((field.flatten(1).mean(1)*weights).sum())
    terms={
        "first":(truth[:,:,0]-w20,p1-p20,v*scale),
        "acc1":(truth[:,:,0]-2*w20+w19,p1-2*p20+p19,a1*scale),
        "acc2":(truth[:,:,1]-2*truth[:,:,0]+w20,p2-2*p1+p20,a2*scale),
    }
    physical=[]
    for name,(flow,native_jump,residual) in terms.items():
        fc=flow-pooled(flow); nc=native_jump-pooled(native_jump)
        corr=pooled(fc*nc)/max((pooled(fc.square())*pooled(nc.square()))**.5,1e-30)
        physical.append(dict(scope=scope, term=name,flow_rms=pooled(flow.square())**.5,
                             native_rms=pooled(native_jump.square())**.5,residual_rms=pooled(residual.square())**.5,
                             pearson=corr,flow_native_cross=pooled(flow*native_jump)))
    h19,h20=h[:,:, -2:].unbind(dim=2)
    residual_anchors=torch.stack((h20,2*h20-h19,-h20),dim=2)
    operator=((1.,0.),(1.,0.),(-2.,1.))
    target=y[:, :, :2]
    cases={"truth":target,
           "legacy-RV":free_output(target,residual_anchors,operator,(1/19,0,0)),
           "legacy-RA":free_output(target,residual_anchors,operator,(0,1/18,1/18)),
           "legacy-RVA":free_output(target,residual_anchors,operator,(1/19,1/18,1/18)),
           "weak-RV":free_output(target,residual_anchors,operator,(mu["RV"]/19,0,0)),
           "weak-RA":free_output(target,residual_anchors,operator,(0,mu["RA"]/18,mu["RA"]/18)),
           "FLOW-A":free_output(target,-torch.stack((f1,f2),dim=2),operator[1:],(mu["FLOW-A"]/18,)*2)}
    assert torch.allclose(cases["legacy-RV"][:,:,0],(y1/20+h20/19)/(1/20+1/19),atol=1e-12,rtol=0)
    rows=[]
    for name,guess in cases.items():
        delta=(guess-target)*scale
        for i in range(2):
            error=delta[:,:,i]
            pull=(h20-target[:,:,i])*scale
            mse=pooled(error.square())
            rows.append(dict(scope=scope,objective=name,lead=i+1,shift_mean=pooled(error),shift_rms=mse**.5,
                             excess_physical_mse=mse,legacy_history_dot=pooled(error*pull),
                             mse_anchor_weight=1/20,legacy_velocity_weight=1/19,legacy_acceleration_weight=1/18))
    return rows,physical


def reachability(study,data,models):
    rows=[]
    actual=historical_residual(data.x,data.previous_p)
    torch_generator=torch.Generator(device="cpu").manual_seed(42)
    ix=slice(0,1)
    x,p=data.x[ix],data.p[ix]
    h0=actual[ix]
    epsilon=study.scale*.001
    pattern=torch.sign(torch.randn((1,2,*h0.shape[-2:]),generator=torch_generator)).to(h0)
    for branch,step,net in models:
        h=h0.clone().requires_grad_(True)
        estimate=net(design(x,p,study.norm,study.scale,branch,h))*study.scale
        gradients=[]
        for target in range(20):
            vector=estimate[:,:,target]
            g,=torch.autograd.grad((vector*pattern.float()).mean(),h,retain_graph=target<19)
            gradients.append(g.square().mean((0,1,3,4)).sqrt().detach())
        with torch.no_grad():
            baseline=estimate.detach()
            for source in range(20):
                changed=h0.clone()
                changed[:,:,source]+=pattern*epsilon
                found=net(design(x,p,study.norm,study.scale,branch,changed))*study.scale
                delta=(found-baseline).square().mean((0,1,3,4)).sqrt()
                for target in range(20):
                    grad=float(gradients[target][source])
                    shift=float(delta[target])
                    if branch=="R-local" and abs(source-target)>3:
                        assert grad==shift==0.
                    rows.append(dict(branch=branch,step=step,history_lead=source+1,target_lead=target+1,
                                     gradient_rms=grad,delta_rms=shift,perturbation=epsilon,
                                     file=data.cases[0]["file"],start=data.cases[0]["start"]))
        endpoint=[r for r in rows if r["branch"]==branch and r["step"]==step and r["history_lead"]>=19 and r["target_lead"]<=2]
        assert all((r["gradient_rms"]>0 and r["delta_rms"]>0) if branch=="R-endpoint"
                   else (r["gradient_rms"]==r["delta_rms"]==0) for r in endpoint)
    keyed_table(OUT/"reachability.csv",rows)
    return rows
