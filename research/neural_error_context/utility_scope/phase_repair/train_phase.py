"""Paired, source-only training of finite displacement and the matched ordinary field."""
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from local_data import HERE, SOURCE, TRAIN, VAL, prepare, device, digest
from phase_net import ARMS, PhaseRepair


def observations(ds, index):
    return [ds[key][index] for key in ('x', 'z', 'c', 'y')]


def criterion(tab):
    domain = tab.groupby(['role', 'domain', 'file'])[['mse','fforma']].mean().groupby(['role','domain']).mean()
    return float(np.log((domain.mse/domain.fforma).groupby('role').mean()).mean())


@torch.no_grad()
def assess(model, ds):
    records = []
    for role in VAL:
        data = ds[role]
        for pos in range(0, len(data['rows']), 6):
            sl = slice(pos, pos+6)
            x, bank, center, y = observations(data, sl)
            p, a, d, path = model(x, bank, center, True)
            values = torch.stack([(f-y).square().mean((1,3,4)) for f in
                                  (p, center, center+a, center+d, bank[:,:,0],bank[:,:,5])]+
                                 [v.square().mean((1,3,4)) for v in (a,d,path)], -1).cpu().numpy()
            for info, seq in zip(data['rows'][sl], values):
                for t in range(20):
                    records.append(dict(**info, role=role, lead=t+1, **dict(zip(
                        ('mse','center','without_path','only_path','fforma','band','add_energy','path_energy','path_size2'),
                        seq[t]))))
    frame = pd.DataFrame(records)
    return criterion(frame), frame


def train(ds, arm, seed, steps):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PhaseRepair(arm).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0008)
    tag = f'{arm}_{seed}_{steps}'
    choices = {r:rng.choice(len(ds[r]['rows']),(steps,4),p=ds[r]['rates']) for r in TRAIN}
    start = time.perf_counter()
    best = np.inf
    logs = []
    for step in range(steps+1):
        row = dict(step=step)
        if step % 150 == 0 or step == steps:
            score, records = assess(model, ds)
            row['criterion'] = score
            if step == 0:
                assert np.array_equal(records.mse, records.center)
            if score < best:
                best = score
                ck = dict(arm=arm, seed=seed, steps=steps, selected=step, criterion=score, weights=model.state_dict())
                torch.save(ck, HERE/(tag+'.pt'))
                records.to_csv(HERE/(tag+'_leads.csv.gz'), index=False)
            print(tag,step,round(score,6),flush=True)
        if step < steps:
            parts = [observations(ds[r],choices[r][step]) for r in TRAIN]
            x,z,center,y = [torch.cat(v) for v in zip(*parts)]
            units = torch.cat([ds[r]['unit'][choices[r][step]] for r in TRAIN])
            pred, additive, path_field, path = model(x,z,center,True)
            err = (pred-y).square().mean((1,3,4))
            loss = (err.mean(1)/units).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norms = [model.head[-1].weight.grad[:2].norm(), model.head[-1].weight.grad[2:].norm(),
                     model.hist[0].weight.grad.norm()]
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(),3)
            row.update(dict(zip(('head_add_grad','head_path_grad','encoder_grad'),(g.item() for g in norms))))
            if step == 1:
                assert min(row[k] for k in ('head_add_grad','head_path_grad','encoder_grad'))>0
            opt.param_groups[0]['lr']=.0008 if step < steps*2/3 else .0002
            opt.step()
            row.update(mse=err.mean().item(),first=err[:,0].mean().item(),first5=err[:,:5].mean().item(),
                       last5=err[:,-5:].mean().item(),objective=loss.item(),grad=grad.item(),
                       add_energy=additive.square().mean().item(),path_energy=path_field.square().mean().item(),
                       path_rms=path.square().mean().sqrt().item(),path_rms_last=path[:,:,-5:].square().mean().sqrt().item())
        row['seconds']=time.perf_counter()-start
        logs.append(row)
        if step % 150 == 0 or step == steps:
            pd.DataFrame(logs).to_csv(HERE/(tag+'_curve.csv'),index=False)
    obj = torch.load(HERE/(tag+'.pt'),map_location='cpu')
    receipt = dict(arm=arm,seed=seed,budget=steps,selected=obj['selected'],sha=digest(HERE/(tag+'.pt')),
                   params=sum(p.numel() for p in model.parameters()),head_code=digest(HERE/'phase_net.py'),
                   seconds=time.perf_counter()-start,train_presentations=steps*12,
                   center_sha=digest(SOURCE/('expanded_hist_affine_42_1200.pt' if arm=='history' else 'expanded_affine_42_1200.pt')),
                   source_ids={r:digest(SOURCE/(r+'_identity.json')) for r in TRAIN+VAL})
    (HERE/(tag+'_receipt.json')).write_text(json.dumps(receipt,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    p.add_argument('--steps',type=int,default=900)
    cfg=p.parse_args()
    device()
    for history in (False,True):
        arms=[a for a in cfg.arms if (a=='history')==history]
        if not arms:
            continue
        ds=prepare(history)
        for seed in cfg.seeds:
            for arm in arms:
                train(ds,arm,seed,cfg.steps)
        del ds
        torch.cuda.empty_cache()


if __name__=='__main__':
    main()
