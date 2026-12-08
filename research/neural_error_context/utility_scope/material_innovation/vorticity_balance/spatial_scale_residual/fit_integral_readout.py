"""Fit endpoint-integrated and mirrored readouts with identical residual output spaces."""

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from audit_free_increments import diagnostics
from data_band import MatchedWindows
from density_model import prepare
from episode_model import UNIT
from fit_broad_coverage import ANCHOR_LABEL, load_supervision
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from fit_phase_clock import source_order
from fit_scale_readout import OUT as DIRECT, ROOT, STEPS
from hidden_cache import HiddenArchive, tensor_keys
from issue_base_broad import original_issued
from issue_direction_panel import TAG
from physical_scores import fit_scores
from prepare_broad_context import OUT as CONTEXT, load_context
from ridge_data import FOLDS
from run_innovations import read_json
from scale_readout import ScaleReadout, centered, expand, inputs, predict
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT = ROOT/'integral_readout'
ARMS = ('left_integral','right_integral')
SEED = 42


def temporal_maps(n):
    direct = torch.eye(n,dtype=torch.float64)-1/n
    integral = torch.ones(n,n,dtype=direct.dtype).tril() @ direct
    lead = torch.arange(1,n+1,dtype=direct.dtype)
    left = integral - torch.outer(lead/lead.sum(), integral.sum(0))
    left *= direct.norm()/left.norm()
    right = left.flip((0,1))
    for value in (left,right):
        assert torch.linalg.matrix_rank(value).item()==n-1
        assert value[0].abs().max()>0
        torch.testing.assert_close(value.sum(0),torch.zeros(n,dtype=value.dtype),rtol=0,atol=1e-13)
        torch.testing.assert_close(value.norm(),direct.norm(),rtol=0,atol=1e-13)
    torch.testing.assert_close(torch.linalg.svdvals(left),torch.linalg.svdvals(right),rtol=0,atol=1e-13)
    return direct,left,right


class IntegratedReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = ScaleReadout()
        _,left,right = temporal_maps(20)
        self.register_buffer('left_integral',left.float())
        self.register_buffer('right_integral',right.float())

    def forward(self, data, ids, arm):
        _,raw,state = self.net(data,ids,'native_signed')
        rate = raw[...,::4,::4].contiguous()
        integrated = torch.einsum('ut,ncthw->ncuhw',getattr(self,arm),rate)
        # The exact map is zero-mean. Remove the floating-point residue before expanding.
        action = expand(centered(integrated),4)
        return data.point[ids]+action, action, state


def fit(path, data, y, draws, arm, dev, truth, rows, definition):
    if (path/'receipt.json').is_file():
        assert verify(path)['definition']==definition
        return
    path.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(SEED)
    model = IntegratedReadout().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    traces, validation = [], []
    for step,ids in enumerate(torch.as_tensor(draws,device=y.device),1):
        point,d,state = model(data,ids,arm)
        e = (point-y[ids]).square()
        opt.zero_grad(set_to_none=True)
        (e.mean()/UNIT**2).backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        a,b,c = (layer.weight.grad.norm() for layer in (model.net.decoder[-1],model.net.query[0],model.net.context[0]))
        if step==1:
            assert torch.equal(point,data.point[ids]) and a>0
        if step==2:
            assert b>0 and c>0
        opt.step()
        stats = (e.mean(),e[:,:,0].mean(),e[:,:,:5].mean(),e[:,:,-5:].mean(),d.square().mean(),
                 d.mean(2).abs().max(),state.var(),grad,a,b,c)
        traces.append([step,*torch.stack(stats).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(model.state_dict(),path/f'step{step}.pt')
        if step%48==0:
            estimate, _ = predict(model,dev,arm)
            error = (estimate-truth).square().mean((1,3,4)).cpu().numpy()
            lead = pd.DataFrame(error).groupby(rows.file.to_numpy()).mean().mean()
            validation.append([step,lead.mean(),lead.iloc[0],lead.iloc[:5].mean(),lead.iloc[-5:].mean()])
    names = ['step','mse','first','early5','late5','energy','mean_defect','state_variance','gradient','head','query','support']
    logs = pd.DataFrame(traces,columns=names)
    logs.to_csv(path/'train.csv',index=False)
    pd.DataFrame(validation,columns=names[:5]).to_csv(path/'validation.csv',index=False)
    assert np.isfinite(traces).all() and logs.mean_defect.max()<2e-7, logs.mean_defect.max()
    save_receipt(path,'receipt.json', definition=definition, arm=arm, updates=len(draws), examples=draws.size,
                 parameters=sum(p.numel() for p in model.parameters()))


def run():
    bank, hidden = MatchedWindows(), HiddenArchive()
    archive = original_issued()
    labels = load_supervision()
    assert labels['rows']==archive['rows']
    roster = checked(CONTEXT,'source_roster.csv')
    direct = DIRECT/str(SEED)
    control = verify(direct)
    reference = checked(direct,'physical_leads.csv.gz').query('arm in ["issued_experts","native_signed","simple_refit","native"]')
    original_draws = checked(direct,'draws.csv.gz')
    OUT.mkdir(exist_ok=True)
    binding = dict(code=sha_file(__file__),protocol=sha_file(ROOT/'INTEGRAL_PROTOCOL.md'),
                   direct=sha_file(direct/'receipt.json'),source=sha_file(CONTEXT/'receipt.json'),
                   data=bank.provenance, seed=SEED, arms=list(ARMS), checkpoints=list(STEPS))
    book = OUT/'definition.json'
    if not book.is_file():
        write(book,binding)
    assert read_json(book)==binding
    rows, actions, weights = [], [], {}
    cov,basis,expert,aux = map(verify,(COVERAGE,BASIS,EXPERTS,AUX))
    for fold, excluded in enumerate(FOLDS):
        m = roster[roster.fold.eq(fold)].reset_index(drop=True)
        pack,ids = load_context(fold,'cuda')
        assert ids==m.source_row.to_list() and set(m.group).isdisjoint(excluded)
        assert tensor_keys(pack.anchor)==m.forecast_sha256.to_list()
        draws = source_order(m,SEED+fold)
        assert original_draws[original_draws.fold.eq(fold)].source_row.to_list()==m.source_row.iloc[draws.flatten()].to_list()
        x,b = (archive[k][ids].cuda() for k in ('x','native'))
        y = labels['y'][ids].cuda()
        training = inputs(x,pack.anchor,b,x.new_tensor(m.rate.to_numpy()),pack.pair)
        _,_,_,panels = batches(bank,hidden,fold,cov,basis,expert)
        panel,item,point = next(q for q in panels if q[0].scope==TAG)
        x = panel.data['x']
        r = panel.data['rows'].reset_index(drop=True)
        assert set(r.file).isdisjoint(m.file) and set(r.group).issubset(excluded)
        runtime = prepare(item,point,x,auxiliary(fold,aux))
        held = inputs(x,point,panel.data['refs']['native'],x.new_tensor(r.rate.to_numpy()),runtime.pair)
        records(rows,panel,fold,ANCHOR_LABEL,0,SEED,point.cpu())
        for arm in ARMS:
            name = f'{fold}/{arm}'
            path = OUT/name
            fit(path,training,y,draws,arm,held,panel.data['y'],r,sha_file(book))
            rcp = verify(path)
            assert rcp['parameters']==read_json(direct/str(fold)/'native_signed/receipt.json')['parameters']
            weights[name] = sha_file(path/'receipt.json')
            for step in STEPS:
                checkpoint = path/f'step{step}.pt'
                assert sha_file(checkpoint)==rcp['products'][checkpoint.name]
                model = IntegratedReadout().cuda().eval()
                model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
                issued,delta = predict(model,held,arm)
                records(rows,panel,fold,arm,step,SEED,issued.cpu())
                diagnostics(actions,panel,arm,fold,panel.data['y'].double()-point.double(),delta.double())
                actions[-1]['checkpoint'] = step
            print(f'Fold {fold}: {arm} scored after {len(draws)} source updates.',flush=True)
    raw = with_columns(pd.DataFrame(rows))
    anchor_parity(raw,reference,ANCHOR_LABEL,ANCHOR_LABEL)
    complete = pd.concat((raw,reference[reference.arm.ne(ANCHOR_LABEL)]),ignore_index=True)
    complete.to_csv(OUT/'physical_leads.csv.gz',index=False,compression=GZIP)
    effect = pd.concat(actions,ignore_index=True)
    np.testing.assert_allclose(effect.reference_mse-effect.twice_alignment+effect.action_energy,
                               effect.corrected_mse,rtol=1e-10,atol=1e-12)
    effect.to_csv(OUT/'action_leads.csv.gz',index=False,compression=GZIP)
    pairs = [(a,ANCHOR_LABEL) for a in (*ARMS,'native_signed')]
    pairs.extend((('left_integral','right_integral'),('left_integral','native_signed'),('right_integral','native_signed')))
    result = fit_scores(complete,pairs,STEPS)
    result.to_csv(OUT/'paired.csv',index=False)
    _,left,right = temporal_maps(20)
    pd.DataFrame({'lead':range(1,21),'left_row_norm':left.norm(dim=1).numpy(),
                  'right_row_norm':right.norm(dim=1).numpy()}).to_csv(OUT/'map_norms.csv',index=False)
    save_receipt(OUT,'receipt.json',definition=sha_file(book),fits=weights,base_updates=control['updates'],
                 updates=len(weights)*STEPS[-1],seed=SEED,new_native_denoises=0,new_confirmation_opened=0)
    print(result.query('view=="full" and rate==0 and metric in ["mse","early5","late5"]')[[
        'arm','reference','checkpoint','metric','effect_pct','group_lo','group_hi']].round(5).to_string(index=False),flush=True)


if __name__=='__main__':
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run()
