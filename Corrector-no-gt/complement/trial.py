"""Write per-window losses, component decompositions and observable diagnostics for released forecasts."""
import argparse
import numpy as np
import torch
from reliability.backbone import configure
from conditional_rollout.memory import flatten
from long_piv.equal_energy import pair
from .rollout import Runner
from .data import OUT,SEEDS,cases,read
ARMS=('native','reference','cheap','analog','climate','legacy','fixed','lead','state','hard','smooth','smoothopen','open','oldopen',
      'prefix','mean','ordered','readout','reversed','shuffled','value20','value100','valuelead','support','prefix_smooth','withinshuffle','reset','orderless','pod_ordered','pod_observed','pod_unordered','pod_flip','pod_meanfield','pod_permute','pod_compact_ordered','pod_compact_observed','pod_compact_unordered','opod_compact_ordered','opod_ordered','oscillator','initialmean','pod_compact_gfixed','pod_compact_glead','pod_compact_gstate','pod_compact_frozen','pod_compact_forget','pod_compact_reverse','refit_state','refit_lead','refit_fixed','published_gate','widehard','widesmooth')
TRANSFER=('native','reference','legacy','smooth','open','own_open','state','own_state','value100','own_value','ordered','pod_ordered','ownpod_ordered','ownpod_observed','ownpod_unordered','refit_state','refit_lead','oldopen','pod_compact_ordered','ownpod_compact_ordered','ownpod_compact_observed','ownpod_compact_unordered','ownopod_compact_ordered')
GEOMETRY=('angle','radius','outside','cos')
METRIC=('mse','temporal_mean','temporal_fluct','g','disagreement','call')
DEEP={'native','reference','smooth','ordered','mean','legacy','own_state','open','pod_ordered','pod_observed','pod_unordered','pod_compact_ordered','opod_compact_ordered'}
PROBES=('plus','minus','energy','valid','mean_gap','energy_gap')
def geometry(v,y,ref,plane):
    U=ref[plane]
    p=(flatten(v)-ref['mean'][:,None])@U
    a=(flatten(y)-ref['mean'][:,None])@U
    pr=p.norm(dim=-1);ar=a.norm(dim=-1)
    rad=(pr-ar).square().mean(1)/4096
    pe=(p-a).square().sum(2).mean(1)/4096
    mse=(v-y).square().mean((1,2,3,4))
    cos=(p*a).sum((1,2))/(pr*ar).sum(1).clamp_min(1.e-20)
    return torch.stack([pe-rad,rad,mse-pe,cos],1)

def probes(center,direction,y):
    pp,mm,ee,valid=pair(center,direction)
    def variance(v):
        return (v-v.mean(2,keepdim=True)).square().mean((2,3,4))
    mean_gap=(pp.mean(2)-mm.mean(2)).abs().flatten(1).max(1).values
    energy_gap=(variance(pp)-variance(mm)).abs().max(1).values
    err=[(v-y).square().mean((1,2,3,4)) for v in (pp,mm,ee)]
    return torch.stack(err+[valid.double().mean(1),mean_gap,energy_gap],1)

@torch.inference_mode()
def evaluate(tag,kind,domain,seed,arms,label,full,H=1200):
    runner=Runner(kind,domain,seed)
    rows=cases(tag)
    modes=list(arms)
    chunks=[];geos=[];pr=[];pod=[];meta=[]
    for i in range(0,len(rows),5):
        group=rows[i:i+5];x=read(group,0,20);y=read(group,20,H)
        batch=[];gg=[];pp=[];p2=[]
        for t,values,detail,ref in runner.windows(x,H,modes):
            if t==0:
                meta.append(torch.stack([ref[k] for k in ('unit','rate','spread','misfit','dist','support')],1).cpu().numpy())
            truth=y[:,:,t:t+20];block=[]
            for a in modes:
                v=values[a]
                e=v-truth;mse=e.square().mean((1,2,3,4));mean=e.mean(2).square().mean((1,2,3))
                g,dis,call=detail[a]
                block.append(torch.stack([mse,mean,mse-mean,g,dis,g.new_full(g.shape,float(call))],1))
            batch.append(torch.stack(block,1).cpu().numpy())
            if full:
                deep=[a for a in modes if a in DEEP]
                gg.append(torch.stack([torch.stack([geometry(values[a],truth,ref,k) for k in ('basis','alternative','global_plane')],1) for a in deep],1).cpu().numpy())
                if 'pod_ordered' in modes:
                    if runner.pod_probe is None:
                        p2.append(np.full((len(x),len(PROBES)),np.nan))
                    else:p2.append(probes(*runner.pod_probe,truth).cpu().numpy())
                if runner.probe is not None:
                    pp.append(probes(*runner.probe,truth).cpu().numpy())
        chunks.append(np.stack(batch,axis=2))
        if gg:geos.append(np.stack(gg,axis=2))
        if pp:pr.append(np.stack(pp,axis=1))
        if p2:pod.append(np.stack(p2,axis=1))
    data=dict(files=[r['file'] for r in rows],re=[r['re'] for r in rows],start=[r['start'] for r in rows],arm=modes,metric=METRIC,
              values=np.concatenate(chunks),meta=np.concatenate(meta),metanames=['unit','rate','spread','misfit','dist','support'])
    if geos:data.update(geometry=np.concatenate(geos),planes=['nearest','alternate','global'],gmetric=GEOMETRY,deep=deep)
    if pod:data.update(pod_probes=np.concatenate(pod),probe_names=PROBES)
    if pr:data.update(probes=np.concatenate(pr),probe_names=PROBES)
    if not np.isfinite(data['values'][:,:,:,:4]).all():raise ValueError('nonfinite forecast')
    np.savez_compressed(OUT/f'trial_{label}_{kind}_{seed}.npz',**data)
    print(label,kind,seed,len(rows),len(arms),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('kind');p.add_argument('domain')
    p.add_argument('--label');p.add_argument('--arms',nargs='+');p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--full',action='store_true');a=p.parse_args()
    configure()
    if a.tag in ('station_middle','forced_test','forced_transfer','paired_sim'):
        from .seal import verify
        verify()
    for seed in a.seeds:
        arms=a.arms or (TRANSFER if a.kind in ('airfoil','dipred') else ARMS)
        evaluate(a.tag,a.kind,a.domain,seed,arms,a.label or a.tag,a.full)
if __name__=='__main__':main()
