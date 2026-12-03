"""Matched training schedules with validation selection at common total updates."""
import argparse
import hashlib
import torch

from ..dy_residual.data import digest, normalization, normalized, read_json, save_json
from ..dy_residual.model import ResidualIF
from ..dy_residual.train import (Corrector, batches, fit_steps, load_model, optimizer_for,
                                 parameters, valid_mse, weight_state)
from .common import DEVICE, ARMS, CFG, OLD, OUT, dataset, old_weight, schedule, setup


def fit(protocol, seed):
    folder = OUT/protocol/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    train, cases = dataset(protocol,'fit')
    valid, validation_cases = dataset(protocol,'selection')
    mean, scale = normalization(train[0],train[2])
    if protocol=='cross':
        stats = torch.load(old_weight(seed,'stage-A'),map_location=DEVICE)
        torch.testing.assert_close(mean,stats['mean'],atol=1e-7,rtol=1e-6)
        torch.testing.assert_close(scale,stats['scale'],atol=1e-7,rtol=1e-6)
        mean,scale = stats['mean'],stats['scale']
    data = normalized(train,mean,scale)
    count = CFG['phase_length']
    streams = [batches(s,len(cases),steps) for s,steps in
               ((seed,count),(seed+1,count),(seed+1103,2*count))]
    receipt = dict(seed=seed,protocol=protocol,mean=mean.flatten().tolist(),scale=scale.flatten().tolist(),
                   fit_cases=[(c['file'],c['start']) for c in cases],
                   validation_cases=[(c['file'],c['start']) for c in validation_cases],
                   stream_sha256=[hashlib.sha256(b''.join(ids.numpy().tobytes()+b'|' for ids in seq)).hexdigest()
                                  for seq in streams],methods={})

    def segment(model, mode, phase, opt, times, tag, begin=0, end=None):
        stream = streams[phase][begin:end]
        rng = torch.Generator().manual_seed((seed,seed+1,seed+1103)[phase]+242)
        return fit_steps(model,mode,data,iter(stream),len(stream),opt,rng,DEVICE,times,tag)

    torch.manual_seed(seed)
    fresh = ResidualIF().to(DEVICE)
    if protocol == 'cross':
        a,b = (old_weight(seed,f'stage-{c}') for c in 'AB')
        prior = read_json(OLD/'formal'/str(seed)/'fit.json')
        stages = [prior['stage_A'],prior['stage_B']]
    else:
        fresh.forecaster.requires_grad_(False)
        stage_a = segment(fresh,'A',0,optimizer_for(fresh),None,'fresh-A')
        weight_state(folder,'stage-A',fresh,mean,scale)
        fresh.forecaster.requires_grad_(True)
        fresh.interpolator.requires_grad_(False)
        stage_b = segment(fresh,'B',1,optimizer_for(fresh),None,'fresh-B')
        weight_state(folder,'stage-B',fresh,mean,scale)
        a,b = (folder/f'stage-{c}.pt' for c in 'AB')
        stages = [stage_a,stage_b]
    receipt['shared_stages'] = {c:dict(sha256=digest(p),training=r) for c,p,r in zip('AB',(a,b),stages)}
    torch.manual_seed(seed)
    initial_f = ResidualIF().to(DEVICE).forecaster
    stage_a,mu,sd = load_model(a,'stage-A',DEVICE)
    assert torch.equal(mu,mean) and torch.equal(sd,scale)
    assert all(torch.equal(p,q) for p,q in zip(initial_f.parameters(),stage_a.forecaster.parameters()))
    receipt['stage_A_oracle_mid_mse'] = valid_mse(stage_a,valid,mean,scale,None,oracle=True)

    for arm in ARMS:
        times = schedule(arm)
        warm = []
        if arm == 'SimpleRes':
            torch.manual_seed(seed)
            model = Corrector('C').to(DEVICE)
            opt = optimizer_for(model)
            warm.append(segment(model,'path',0,opt,times,arm))
            early = valid_mse(model,valid,mean,scale,times)
            warm.append(segment(model,'path',1,opt,times,arm))
        else:
            early = valid_mse(stage_a,valid,mean,scale,times)
            after_b = arm.startswith('B-')
            model,_,_ = load_model(b if after_b else a,arm,DEVICE)
            warm.append(stages[0])
            warm.append(stages[1] if after_b else segment(model,'path',1,optimizer_for(model),times,arm))
        opt = optimizer_for(model)
        boundary = valid_mse(model.eval(),valid,mean,scale,times)
        candidates = []
        history = warm.copy()
        best_score = float('inf')
        start = 2*count
        for step in CFG['candidates']:
            if step > start:
                history.append(segment(model,'path',2,opt,times,arm,start-2*count,step-2*count))
            score = valid_mse(model.eval(),valid,mean,scale,times)
            print('candidate',protocol,seed,arm,step,score,flush=True)
            candidates.append([step,score])
            if score < best_score:
                best_score = score
                weight_state(folder,arm,model,mean,scale)
            start = step
        weight_state(folder,arm+'-1200',model,mean,scale)
        chosen = min(candidates,key=lambda x:(x[1],x[0]))[0]
        record = dict(early_300=early,boundary_600=boundary,candidates=candidates,selected_step=chosen,
                      sha256=digest(folder/(arm+'.pt')),parameters=parameters(model),
                      seconds=sum(r['seconds'] for r in history),windows=sum(r['windows_seen'] for r in history),
                      phase_records=history)
        if times:
            chosen_model,_,_ = load_model(folder/(arm+'.pt'),arm,DEVICE)
            record['oracle_mid_mse'] = valid_mse(chosen_model,valid,mean,scale,times,oracle=True)
        receipt['methods'][arm] = record
    save_json(folder/'training.json',receipt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('protocol',choices=['cross','same'])
    parser.add_argument('seed',type=int,choices=CFG['seeds'])
    args = parser.parse_args()
    setup()
    fit(args.protocol,args.seed)
