"""Train identical physical-band residual heads across exactly paired source conditions."""

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from audit_free_increments import diagnostics
from band_geometry import coefficients, dct_matrix
from data_band import MatchedWindows
from density_model import prepare
from episode_model import UNIT
from fit_actual_predictors import input_bundle
from fit_conditioned import metadata
from fit_dictionary import BASIS, COVERAGE, EXPERTS, packet
from fit_episode import strategy
from fit_experts import initial, restore as restore_anchor
from fit_horizon_state import save_receipt, verify
from fit_joint_risk import HISTORY_FITS, NATIVE_FITS
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import load
from fit_pairs import AUX, auxiliary
from fit_residual_coordinates import coefficients as prior_weights
from hidden_cache import HiddenArchive, tensor_keys
from physical_fields import BANDS, KEYS, SCOPES, ROOT, geometry, masks
from physical_scores import fit_scores
from ridge_data import FOLDS
from run_innovations import read_json
from scale_readout import ScaleReadout, centered, inputs, predict
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from source_geometry import OUT as GRIDS, source_rows
from train_prefix import configure

OUT = ROOT/'coverage_fits'
ARMS = ('piv_signed','cfd_signed','mixed_signed','mixed_motion')
STEPS = (120,240)
KEY = ['file','group','boundary','rate']
BASE = 'issued_experts'


@dataclass
class PhysicalInputs:
    values: object
    mask: tuple

    @property
    def point(self):
        return self.values.point

    def __len__(self):
        return len(self.point)


def combine(a,b):
    x,y=a.values,b.values
    cat=lambda r,s:torch.cat((r,s))
    legal=type(x)(cat(x.point,y.point),cat(x.common,y.common),{'native':cat(x.drivers['native'],y.drivers['native'])},
                  cat(x.correct_support,y.correct_support),cat(x.motion_support,y.motion_support),
                  tuple(cat(r,s) for r,s in zip(x.amplitude,y.amplitude)))
    return PhysicalInputs(legal,tuple(cat(r,s) for r,s in zip(a.mask,b.mask)))


class PhysicalReadout(ScaleReadout):
    def forward(self,data,idx,arm):
        val = data.values
        known = val.motion_support if arm=='mixed_motion' else val.correct_support
        state = self.context(known[idx]).mean(2,keepdim=True)
        query = self.query(torch.cat((val.common[idx],val.drivers['native'][idx]),dim=1))
        weak = self.decoder(torch.cat((query,state.expand(-1,-1,20,-1,-1)),dim=1))
        a,b = weak.chunk(2,dim=1)
        # Continuous-cosine synthesis from the coarse coefficients. The gain of four preserves RMS.
        h,w = (dct_matrix(k,weak.device,weak.dtype) for k in (32,64))
        small = coefficients(centered(a))*data.mask[0][idx,None,None]
        small = small + coefficients(centered(b))*data.mask[1][idx,None,None]
        action = centered(h[:8].T @ small @ w[:16])*(4*UNIT)
        return val.point[idx]+action, action, state


def make_inputs(x,p,b,r,pack):
    data = inputs(x,p,b,x.new_tensor(r.rate.to_numpy()),pack)
    resolved = masks(r,p.double())
    return PhysicalInputs(data,tuple(resolved[k][:,:8,:16] for k in BANDS[1:3]))


def schedules(meta, seed):
    rng = np.random.default_rng(seed)
    sources = []
    assignment = np.zeros(len(meta),dtype=bool)
    for _, original in meta.groupby('file',sort=True):
        windows = [t.sort_values('rate').index.to_numpy() for _,t in original.groupby('boundary',sort=True)]
        assert len(windows)==2 and all(meta.iloc[i].rate.to_list()==[1,2] for i in windows)
        assignment[windows[rng.integers(2)]] = True
        sources.append(windows)
    draw = np.array([[i for f in rng.choice(len(sources),4,replace=False) for i in sources[f][rng.integers(2)]]
                      for _ in range(STEPS[-1])])
    two_medium=draw+len(meta)*assignment[draw]
    groups={'piv_signed':draw,'cfd_signed':draw+len(meta),'mixed_signed':two_medium,'mixed_motion':two_medium}
    for v in groups.values():
        assert np.array_equal(v%len(meta),draw) and len(np.unique(v))==len(meta)
    return groups,assignment


def fit(path,data,truth,order,kind,seed,design,panels):
    if (path/'receipt.json').is_file():
        assert verify(path)['definition']==design
        return
    path.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    net = PhysicalReadout().cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.001)
    trace, validation = [], []
    for step,idx in enumerate(torch.as_tensor(order,device=truth.device),1):
        v,d,state=net(data,idx,kind)
        e=(v-truth[idx]).square()
        opt.zero_grad(set_to_none=True)
        (e.mean()/UNIT**2).backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        a,b,c=(block.weight.grad.norm() for block in (net.decoder[-1],net.query[0],net.context[0]))
        if step==1:
            assert torch.equal(v,data.point[idx]) and a>0
        if step==2:
            assert b>0 and c>0
        opt.step()
        stat=(e.mean(),e[:,:,0].mean(),e[:,:,:5].mean(),e[:,:,-5:].mean(),d.square().mean(),
              d.mean(2).abs().max(),state.var(),norm,a,b,c)
        trace.append([step,*torch.stack(stat).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(net.state_dict(),path/f'step{step}.pt')
        if step%40==0:
            for panel,t in panels:
                estimate,_=predict(net,t,kind)
                mse=(estimate-panel.data['y']).square().mean((1,3,4)).cpu().numpy()
                lead=pd.DataFrame(mse).groupby(panel.data['rows'].file.to_numpy()).mean().mean()
                validation.append([step,panel.scope,lead.mean(),lead.iloc[0],lead.iloc[:5].mean(),lead.iloc[-5:].mean()])
    names=['step','mse','first','early5','late5','energy','mean_defect','variance','gradient','head','query','support']
    log=pd.DataFrame(trace,columns=names)
    log.to_csv(path/'train.csv',index=False)
    assert np.isfinite(trace).all() and log.mean_defect.max()<2e-7, log.mean_defect.max()
    pd.DataFrame(validation,columns=['step','scope',*names[1:5]]).to_csv(path/'validation.csv',index=False)
    save_receipt(path,'receipt.json',definition=design,updates=len(order),examples=order.size,
                 source_unique=int(len(np.unique(order))),parameters=sum(p.numel() for p in net.parameters()),
                 seed=seed,arm=kind)


@torch.no_grad()
def matched_inputs(bank, archive, fold, config, geometry_rows):
    source_a, source_b, held, _, _, cutoff, *_ = bank.fold(fold)
    a,b=(p.data['rows'][KEY].reset_index(drop=True).assign(index=lambda d:d.index) for p in (source_a,source_b))
    pairs=a.merge(b,on=KEY,suffixes=('_piv','_cfd'),validate='one_to_one')
    pairs=pairs[pairs.boundary.isin((38,956))].reset_index(drop=True)
    for panel, key, name in ((source_a,'index_piv','piv'),(source_b,'index_cfd','cfd')):
        candidates=panel.data['x'][pairs[key].to_list()]
        pairs[name+'_stages']=[k in archive.index for k in tensor_keys(candidates)]
    complete=pairs.piv_stages & pairs.cfd_stages
    fully_preissued=complete.groupby(pairs.file).transform('all')
    pairs=pairs[fully_preissued].reset_index(drop=True)
    assert set(pairs.group).isdisjoint(FOLDS[fold]) and len(pairs)==(36,36,48)[fold]
    n = len(pairs)
    stem,proxy=strategy('measured',fold,42,cutoff)
    mains=[load(path/str(fold)/'pair_mse',960) for path in (NATIVE_FITS,HISTORY_FITS)]
    coef=prior_weights(fold)
    stat=BASIS/f'stats_{fold}.json'
    assert sha_file(stat)==config['basis']['products'][stat.name]
    std=read_json(stat)
    expert=EXPERTS/str(fold)/'expert_aligned'
    assert sha_file(expert/'receipt.json')==config['experts']['fits'][f'{fold}/expert_aligned']
    model=restore_anchor(expert,480,initial(fold))
    aux=auxiliary(fold,config['aux'])

    def make(panel,ids,meta,mode):
        legal=input_bundle(panel,ids,archive,stem,proxy,mains,coef)
        scale=tuple(legal.past.new_tensor(std[k]) for k in ('center','scale'))
        tag='measured' if mode=='real' else 'numerical'
        bundle, p=packet(legal,scale,metadata(panel,ids,tag),model)
        x,b=panel.data['x'][ids],panel.data['refs']['native'][ids]
        auxpack=prepare(bundle,p,x,aux)
        return make_inputs(x,p,b,meta,auxpack.pair)

    values,targets,window_hash=[],[],[]
    for panel,key,mode in ((source_a,'index_piv','real'),(source_b,'index_cfd','numerical')):
        ids=pairs[key].to_list()
        row=source_rows(pairs[KEY],mode)
        values.append(make(panel,ids,row,mode))
        targets.append(panel.data['y'][ids])
        window_hash.append(tensor_keys(panel.data['x'][ids]))
    assert all(len(v)==n for v in values)
    evaluate=[]
    for panel in held:
        if panel.scope not in SCOPES:
            continue
        row=panel.data['rows'].assign(fold=fold)[KEYS].merge(geometry_rows[panel.scope],on=KEYS,validate='one_to_one')
        assert row[KEYS].equals(panel.data['rows'].assign(fold=fold)[KEYS].reset_index(drop=True))
        assert set(row.file).isdisjoint(pairs.file)
        content=tensor_keys(panel.data['x'])
        assert set(content).isdisjoint(window_hash[0]) and set(content).isdisjoint(window_hash[1])
        mode='real' if panel.scope==SCOPES[0] else 'numerical'
        evaluate.append((panel,make(panel,slice(None),row,mode)))
    return combine(*values),torch.cat(targets),pairs.assign(piv_sha256=window_hash[0],cfd_sha256=window_hash[1]),evaluate


def run(seed):
    geometry_rows,_,grids=geometry()
    book=verify(GRIDS)
    bank,archive=MatchedWindows(),HiddenArchive()
    parent=(OUT/str(seed))
    parent.mkdir(parents=True,exist_ok=True)
    config={k:verify(p) for k,p in (('coverage',COVERAGE),('basis',BASIS),('experts',EXPERTS),('aux',AUX))}
    design=dict(code=sha_file(__file__),protocol=sha_file(ROOT/'COVERAGE_PROTOCOL.md'),source_grids=sha_file(GRIDS/'receipt.json'),
                prior_grids=grids, data=bank.provenance, steps=list(STEPS),seed=seed,arms=list(ARMS))
    spec=parent/'definition.json'
    if not spec.exists():
        write(spec,design)
    assert read_json(spec)==design and book['velocity_values_read']==0
    outputs,actions,rosters,draws,weights=[],[],[],[],{}
    for fold in range(len(FOLDS)):
        data,truth,pairs,held=matched_inputs(bank,archive,fold,config,geometry_rows)
        generated,assign=schedules(pairs,seed+fold)
        rosters.append(pairs.assign(fold=fold,mixed_cfd=assign))
        for p,v in held:
            refs=p.references
            records(outputs,p,fold,BASE,0,seed,v.point.cpu())
            for c in ('native','simple_refit','strong_direct','ordinary_ridge','empirical','strong_state_history'):
                if c in refs:
                    records(outputs,p,fold,c,0,seed,refs[c].cpu())
        for arm,order in generated.items():
            name=f'{fold}/{arm}'
            location=parent/name
            draws.append(pd.DataFrame(dict(fold=fold,arm=arm,step=np.repeat(np.arange(1,STEPS[-1]+1),8),
                rank=np.tile(np.arange(8),STEPS[-1]),pair=order.flatten()%len(pairs),cfd=order.flatten()>=len(pairs))))
            fit(location,data,truth,order,arm,seed,sha_file(spec),held)
            w=verify(location)
            weights[name]=sha_file(location/'receipt.json')
            assert w['source_unique']==len(pairs)
            for step in STEPS:
                f=location/f'step{step}.pt'
                assert sha_file(f)==w['products'][f.name]
                head=PhysicalReadout().cuda().eval()
                head.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
                for panel,view in held:
                    estimate,delta=predict(head,view,arm)
                    records(outputs,panel,fold,arm,step,seed,estimate.cpu())
                    if step==STEPS[-1]:
                        diagnostics(actions,panel,arm,fold,panel.data['y']-view.point,delta)
            print(f'Fold {fold} {arm}: {len(pairs)} source windows, {len(order)} updates.',flush=True)
    raw=with_columns(pd.DataFrame(outputs))
    anchor=checked(EXPERTS,'physical_leads.csv.gz').query('scope in @SCOPES and checkpoint==480')
    anchor_parity(raw,anchor,BASE,'expert_aligned')
    raw.to_csv(parent/'physical_leads.csv.gz',index=False,compression=GZIP)
    pd.concat(actions).to_csv(parent/'action_leads.csv.gz',index=False,compression=GZIP)
    pd.concat(draws).to_csv(parent/'draws.csv.gz',index=False,compression=GZIP)
    pd.concat(rosters).to_csv(parent/'source_pairs.csv',index=False)
    ratios=[(arm,BASE) for arm in ARMS]+[('mixed_signed',ref) for ref in (*ARMS[:2],ARMS[-1])]
    table=fit_scores(raw,ratios,STEPS)
    table.to_csv(parent/'paired.csv',index=False)
    save_receipt(parent,'receipt.json',definition=sha_file(spec),fits=weights,updates=len(weights)*STEPS[-1],
                 native_denoises=0,new_confirmation_opened=0)
    print(table.query('view=="full" and metric=="mse" and rate==0')[[
        'scope','checkpoint','arm','reference','effect_pct','group_lo','group_hi']].round(6).to_string(index=False),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--seed',type=int,choices=(42,7,109),default=42)
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run(cli.parse_args().seed)
