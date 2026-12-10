"""Compare signed directions in matched physical bands without issuing another Native trajectory."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire import CACHE, save
from acquire_poitiers import sha_file, write
from band_geometry import coefficients
from data_band import MatchedWindows
from episode_model import coarse
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from hidden_cache import HiddenArchive
from observed_pairs import forecast
from physical_fields import BANDS, KEYS, ROOT, SCOPES, geometry, lowpass, masks
from regime_data import HISTORY
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT = ROOT/'direction_audit'
BLOCKS = {'first5':range(5),'middle10':range(5,15),'last5':range(15,20)}
EPS = 1e-16


def centered(x):
    return x-x.mean(dim=2,keepdim=True)


def slope(x):
    t = x.new_tensor([-1.5,-.5,.5,1.5])[None,None,:,None,None]
    return (t*x).sum(dim=2,keepdim=True)/5


def support(observed, rate, model):
    small = coarse(observed)
    q, previous, truth = forecast(model,small,rate,'forward')
    common = rate.eq(1).long()

    def select(x):
        return x.permute(0,3,1,2,4,5)[torch.arange(len(x),device=x.device),common]

    error = select(truth-q)
    motion = select(q-previous)
    return error,motion


def directions(x, point, native, history, inverse, row, aux):
    rate = x.new_tensor(row.rate.to_numpy())
    physical = masks(row,x.double())
    low = physical[BANDS[0]] | physical[BANDS[1]]
    blurred = lowpass(x.double(),low).float()
    error, motion = support(x,rate,aux)
    softened, _ = support(blurred,rate,aux)
    time = torch.arange(1,21,device=x.device,dtype=x.dtype)[None,None,:,None,None]

    def lift(s):
        return (slope(s)*time).repeat_interleave(4,-2).repeat_interleave(4,-1)

    anchor = point.double()
    native_gap = native.double()-anchor
    result = dict(native=native_gap, reflected=native_gap.flip(-1),
                  observed_trend=(x[:,:,-1:]-x[:,:,-5:-4])*time/4,
                  observed_error=lift(error), auxiliary_motion=lift(motion), filtered_error=lift(softened),
                  damping=-anchor, inverse_gap=inverse.double()-anchor, history_gap=history.double()-anchor)
    cues = {k:coefficients(centered(v.double())) for k,v in result.items()}
    past = coefficients(x.double())
    return cues,past,physical,error,softened


def outside(action, left, right):
    norm = lambda q:q/q.norm(dim=1,keepdim=True).clamp_min(EPS)
    a = norm(left)
    b = norm(right-(a*right).sum(1,keepdim=True)*a)
    result = action-(action*a).sum(1,keepdim=True)*a-(action*b).sum(1,keepdim=True)*b
    assert (result*a).sum(1).abs().max()<1e-10 and (result*b).sum(1).abs().max()<1e-10
    return result


def summarize_block(point, error, choices, meta, mask, **label):
    n = len(error)
    e = (error*mask).flatten(1)
    energy = e.square().mean(1)
    drift = (point.diff(dim=2)*mask).square().mean((1,2,3,4)).sqrt()
    base = e.norm(dim=1)
    encoded = {k:(v*mask).reshape(n,-1) for k,v in choices.items()}
    available = {k:v for k,v in encoded.items() if k not in ('history_gap','inverse_gap')}
    result = []
    for arm, raw in available.items():
        for space in ('raw','outside'):
            vector = outside(raw,encoded['history_gap'],encoded['inverse_gap']) if space=='outside' else raw
            norm = vector.norm(dim=1)
            assert norm.min()>1e-12, (arm,space,label)
            unit = vector/norm[:,None]
            d = unit*(.1*drift*np.sqrt(e.size(1)))[:,None]
            power = d.square().mean(1)
            torch.testing.assert_close(power,(.1*drift).square(),rtol=1e-9,atol=1e-14)
            dot = (e*d).mean(1)
            gain = (dot/power.clamp_min(EPS)).clamp(0,4)
            result.append(meta.assign(**label,arm=arm,space=space, band_mse=energy.cpu().numpy(),
                aligned_cosine=((unit*e).sum(1)/base.clamp_min(EPS)).cpu().numpy(),
                retained_direction=(norm/raw.norm(dim=1).clamp_min(EPS)).square().cpu().numpy(),
                twice_alignment=(2*dot).cpu().numpy(), action_energy=power.cpu().numpy(),
                signed_gain=(2*dot-power).cpu().numpy(), bounded_oracle=(2*gain*dot-gain.square()*power).cpu().numpy()))
    return result


def calculate(meta, p, y, cues, past, grid, error_support, filtered_support):
    raw, coverage = [], []
    error = coefficients(y.double()-p.double())
    point = coefficients(p.double())
    all_risk = error.square().mean((1,2,3,4))
    np.testing.assert_allclose(all_risk.cpu(),(y.double()-p.double()).square().mean((1,2,3,4)).cpu(),rtol=1e-12)
    n = len(p)
    row = meta.assign(reference_mse=all_risk.cpu().numpy())
    for name,m in grid.items():
        band = m[:,None,None]
        coverage.append(row.assign(band=name, modes=m.flatten(1).sum(1).cpu().numpy(),
            obs_increment_mse=(past.diff(dim=2)*band).square().mean((1,2,3,4)).cpu().numpy(),
            band_error_mse=(error*band).square().mean((1,2,3,4)).cpu().numpy(),
            auxiliary_error_mse=error_support.square().mean((1,2,3,4)).cpu().numpy(),
            filtered_auxiliary_mse=filtered_support.square().mean((1,2,3,4)).cpu().numpy()))
        for label,idx in BLOCKS.items():
            raw.extend(summarize_block(point[:,:,idx],error[:,:,idx],{k:v[:,:,idx] for k,v in cues.items()},row,band,
                                       band=name,view='full',lead_block=label,lead_count=len(idx)))
        clock = torch.as_tensor(meta.rate.to_numpy(),device=p.device)
        for cadence,idx in ((1,list(range(1,20,2))),(2,list(range(10)))):
            take = clock.eq(cadence)
            assert take.any()
            common = {k:v[take][:,:,idx] for k,v in cues.items()}
            direct = error[take][:,:,idx]
            aligned = row.loc[meta.rate.eq(cadence)].copy()
            assert len(aligned)==int(take.sum())
            aligned['reference_mse'] = direct.square().mean((1,2,3,4)).cpu().numpy()
            raw.extend(summarize_block(point[take][:,:,idx],direct,common,aligned,band[take],band=name,view='common',
                                       lead_block='common10',lead_count=len(idx)))
    c=pd.concat(coverage,ignore_index=True)
    by=c.groupby(KEYS).band_error_mse.sum()
    np.testing.assert_allclose(by.loc[pd.MultiIndex.from_frame(meta[KEYS])],all_risk.cpu(),rtol=1e-12)
    return pd.concat(raw,ignore_index=True),c


def aggregate(raw, coverage):
    keys = ['scope','rate','view','band','lead_block','lead_count','space','arm']
    metrics = ['reference_mse','band_mse','signed_gain','bounded_oracle','aligned_cosine','retained_direction',
               'twice_alignment','action_energy']
    file = raw.groupby([*keys,'file'])[metrics].mean()
    out = file.groupby(level=keys).mean().reset_index()
    for name in ('band_mse','signed_gain','bounded_oracle','twice_alignment','action_energy'):
        out[name+'_pct']=100*out[name]/out.reference_mse
    c = coverage.copy()
    c['band_fraction']=c.band_error_mse/c.reference_mse
    s = c.groupby(['scope','rate','band','file'])[['modes','band_fraction','obs_increment_mse','auxiliary_error_mse',
                                                    'filtered_auxiliary_mse']].mean()
    s = s.groupby(level=['scope','rate','band']).mean().reset_index()
    return out,s


@torch.inference_mode()
def run():
    geometry_rows, roster, chain = geometry()
    OUT.mkdir(exist_ok=True)
    roster.to_csv(OUT/'matched_roster.csv',index=False)
    fixed = dict(protocol=sha_file(ROOT/'PROTOCOL.md'), code=sha_file(Path(__file__)), grids=chain,
                 roster=sha_file(OUT/'matched_roster.csv'), native_denoises=0, new_confirmation_opened=0)
    write(OUT/'design.json',fixed)
    bank,archive=MatchedWindows(),HiddenArchive()
    coverage,basis,experts,aux=map(verify,(COVERAGE,BASIS,EXPERTS,AUX))
    collected,components,anchors=[],[],[]
    for fold in range(len(FOLDS)):
        _,_,_,batch=batches(bank,archive,fold,coverage,basis,experts)
        surrogate=auxiliary(fold,aux)['forward']
        for panel,item,p in batch:
            if panel.scope not in SCOPES:
                continue
            rows=panel.data['rows'].reset_index(drop=True)
            match=rows.assign(fold=fold)[KEYS].merge(geometry_rows[panel.scope],on=KEYS,validate='one_to_one')
            assert match[KEYS].equals(rows.assign(fold=fold)[KEYS])
            np.testing.assert_allclose(match.observation_end_s,rows.time_observed,rtol=0,atol=2e-5)
            match=match.assign(scope=panel.scope)
            x=panel.data['x']
            native=panel.data['refs']['native']
            h=panel.data['refs'][HISTORY]
            q=item.base.fine.data.centers[:,0]
            cues,past,grid,orig,filtered=directions(x,p,native,h,q,match,surrogate)
            # Only scoring receives the medium's true endpoint trajectory.
            r,c=calculate(match,p,panel.data['y'],cues,past,grid,orig,filtered)
            collected.append(r)
            components.append(c)
            for key,v in (('issued_experts',p),('frozen_inverse',q),('native',native),('pure_history',h)):
                records(anchors,panel,fold,key,0,42,v.cpu())
            print(f'{panel.scope} fold {fold}: {len(rows)} previously issued windows in physical coordinates.',flush=True)
    physical=with_columns(pd.DataFrame(anchors))
    old=checked(EXPERTS,'physical_leads.csv.gz').query('scope in @SCOPES')
    anchor_parity(physical,old[old.checkpoint.eq(480)],'issued_experts','expert_aligned')
    anchor_parity(physical,old,'frozen_inverse','frozen')
    trace,cov=pd.concat(collected,ignore_index=True),pd.concat(components,ignore_index=True)
    summary, observations=aggregate(trace,cov)
    observed_keys=['file','group','boundary','rate','fold','view','band','lead_block','space','arm']
    assert not trace.duplicated(['scope',*observed_keys]).any()
    joined=trace[trace.scope.eq(SCOPES[0])].merge(trace[trace.scope.eq(SCOPES[1])],on=observed_keys,
                                               validate='one_to_one',suffixes=('_piv','_cfd'))
    assert len(joined)*2==len(trace)
    paired=joined[[*observed_keys,'reference_mse_piv','reference_mse_cfd','aligned_cosine_piv','aligned_cosine_cfd',
                   'signed_gain_piv','signed_gain_cfd','bounded_oracle_piv','bounded_oracle_cfd']]
    paired.to_csv(OUT/'paired_windows.csv.gz',index=False,compression=GZIP)
    physical.to_csv(OUT/'physical_baselines.csv.gz',index=False,compression=GZIP)
    trace.to_csv(OUT/'signed_blocks.csv.gz',index=False,compression=GZIP)
    summary.to_csv(OUT/'summary.csv',index=False)
    observations.to_csv(OUT/'observation_band.csv',index=False)
    cov.to_csv(OUT/'coverage.csv.gz',index=False,compression=GZIP)
    save_receipt(OUT,'receipt.json', design=sha_file(OUT/'design.json'),data=bank.provenance,windows_each=64,
                 files_each=16,new_native_denoises=0,new_confirmation_opened=0)
    show=summary.query('view=="full" and lead_block=="middle10" and band=="4_to_8cm" and space=="outside"')
    print(show[['scope','rate','arm','aligned_cosine','signed_gain_pct','bounded_oracle_pct']]
          .round(6).to_string(index=False),flush=True)


if __name__=='__main__':
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run()
