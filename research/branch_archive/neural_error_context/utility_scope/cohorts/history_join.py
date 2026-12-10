"""Join typed registered files to pre-existing scored rows, verified training pools and official indices."""
import json,subprocess
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from reserve_panel import ROOT,V5,ARCH,GEOS,H,canon
REPO=V5.parents[1];OLD=REPO.parent
HOME=OLD.parents[1]
HIST=OLD/'wake_audit/results'
def history():
    idx=defaultdict(lambda: defaultdict(list));manifest={}
    def evidence(p):manifest[str(p.relative_to(HOME))]=H(p.read_bytes())
    def note(m,g,f,kind,source):
        if g in GEOS:idx[(m,g,canon(f))][kind].append(source)
    def add_score(path,condition,geometry,modality):
        kwargs={'usecols':lambda x:x in ['domain','tag','file','arm','method','loss','mse','start']}
        raw=pd.read_csv(path,**kwargs);z=raw[condition(raw)];evidence(path)
        assert ('mse' in z and z.mse.notna().all()) or ('loss' in z and z.loss.notna().all())
        for rs in z[['file']].drop_duplicates().itertuples(index=False):note(modality,geometry,rs.file,'corrector_score',str(path.relative_to(OLD)))
    for g in GEOS:
        p=OLD/'conditional_rollout/results/trajectories.csv.gz'
        add_score(p,lambda z:z.domain.eq('new_'+g)&z.arm.ne('native'),g,'real')
        p=OLD/('long_piv/results/windows_'+g+'_legacy_dipred_42.csv.gz')
        if p.exists():add_score(p,lambda z:z.arm.ne('native'),g,'real')
    add_score(OLD/'complement/results/trajectory_scores.csv.gz',lambda z:z.tag.eq('paired_sim')&z.arm.ne('native'),'cylinder','numerical')
    add_score(OLD/'complement/results/hindcast_eval_fresh_deforming_42.csv.gz',lambda z:z.method.notna(),'fsi','real')
    add_score(OLD/'complement/results/trajectory_scores.csv.gz',lambda z:z.tag.eq('forced_test')&z.arm.ne('native'),'controlled_cylinder','real')
    for g in GEOS:
        p=OLD/'complement/results/data_followup_fresh_driven_sim.json'
        if g=='controlled_cylinder' and p.exists():
            w=OLD/'complement/results/hindcast_eval_fresh_driven_sim_42.csv.gz'
            if w.exists():add_score(w,lambda z:z.method.notna(),g,'numerical')
    h=HIST/'record_history.csv';evidence(h)
    for r in pd.read_csv(h,keep_default_na=False).to_dict('records'):
        g,m,f=r['domain'],r['kind'],r['file']
        if g not in GEOS:continue
        if r['backbone_train'] or r['reference_fit']:note(m,g,f,'corrector_fit',r['backbone_train']+' '+r['reference_fit'])
        if r['forecast_role'] in ('development','calibration','test','train'):
            note(m,g,f,'other_forecast_role',r['forecast_role'])
        if r.get('prior_risk_windows') and int(r['prior_risk_windows'])>0:note(m,g,f,'risk_training',r['prior_risk_windows'])
        if r.get('payload_sha256'):note(m,g,f,'raw_sha',r['payload_sha256'])
        note(m,g,f,'ledger',r.get('object','') or 'record_history.csv')
        if r.get('prior_roles','').strip():note(m,g,f,'prior_registry',r['prior_roles'].strip())
    locks=json.loads((HIST/'history_sources.json').read_text());evidence(HIST/'history_sources.json')
    for g in GEOS:
        result=HOME/'TransPDE/experiments/paper_reproduction/reported_results/raw'/f'main_{g}_paper_seed0/result.json'
        result_hash=H(result.read_bytes());assert result_hash==locks[str(result.relative_to(HOME))]
        scores=json.loads(result.read_text());assert scores['dataset']==g and not scores['config']['max_val_batches'];evidence(result)
        for m,sp in [('real','train'),('numerical','train'),('real','val'),('real','test')]:
            path=ARCH/g/'hf_dataset'/f'{sp}_index_{m}.json';evidence(path);assert manifest[str(path.relative_to(HOME))]==locks[str(path.relative_to(HOME))]
            rows=json.loads(path.read_text())
            if sp!='train':assert len(rows)==scores[{'val':'validation','test':'test'}[sp]]['n_samples']
            for n,k in pd.DataFrame(rows).groupby('sim_id').size().items():note(m,g,n,'other_scored' if sp!='train' else 'other_train_pool',f'TransPDE {sp}: {k} windows')
    c=OLD/'complement/results/prior_workspace_usage.csv';evidence(c)
    for r in pd.read_csv(c,keep_default_na=False).to_dict('records'):
        if r.get('evaluated') is True or r.get('evaluated')=='True':note(r['kind'],r['domain'],r['file'],'other_scored','Forecast risk prediction evaluation')
        if r.get('validation') is True or r.get('validation')=='True':note(r['kind'],r['domain'],r['file'],'other_scored','Forecast risk validation')
    return idx,manifest
def main():
    hist,sources=history();result=[];sumrows=[]
    ledger=pd.read_csv(HIST/'record_history.csv',keep_default_na=False)
    aliases=defaultdict(list)
    for r in ledger.to_dict('records'):
        if r['payload_sha256']:aliases[r['payload_sha256']].append((r['kind'],r['domain'],canon(r['file'])))
    fieldproof=ROOT/'v5_older_content_matches.csv'
    frame_table=pd.read_csv(fieldproof,keep_default_na=False) if fieldproof.is_file() else pd.DataFrame()

    for ph in ('confirmation','replication'):
        raw=json.loads((V5/'reservation.json').read_text())['panels'][ph]
        lid=json.loads((V5/(ph+'_lineage.json')).read_text());uniq={(v['domain'],v['file']):v['unique'] for v in lid['files']}
        for r in raw:
            m,g,f=r['modality'],r['geometry'],r['file'];ident=(m,g,canon(f));z=hist[ident];other='real' if m=='numerical' else 'numerical'
            earlier=z.get('corrector_score',[]);fit=z.get('corrector_fit',[]);sc=z.get('other_scored',[])
            prior_alias=[]
            for hh in z.get('raw_sha',[]):
                for old in aliases[hh]:
                    if old!=ident and (hist[old].get('corrector_score') or hist[old].get('corrector_fit')):prior_alias.append('full time+velocity SHA: '+ '/'.join(old))
            if len(frame_table):
                for rr in frame_table[(frame_table.phase==ph)&(frame_table.domain==r['domain'])&(frame_table.file==f)&(~frame_table.same_typed)].itertuples():
                    prior_alias.append(f'{rr.identical_distinct_frames} matching frames: {rr.old_modality}/{rr.old_geometry}/{rr.old_canonical}')
            group='same_file_corrector_score' if earlier else 'same_content_other_id_corrector' if prior_alias else 'same_file_corrector_fit' if fit else 'same_file_other_evaluation' if sc else 'other_fit_or_train_pool' if z.get('other_train_pool') or z.get('risk_training') else 'only_listed_or_unverified'
            result.append(dict(phase=ph,domain=r['domain'],file=f,modality=m,geometry=g,canonical=canon(f),v5_content_unique=uniq[r['domain'],f],status=group,prior_alias_evidence=' | '.join(prior_alias),verified_corrector_score=' | '.join(earlier),verified_corrector_fit=' | '.join(fit),other_completed_evaluations=' | '.join(sc),other_train_pool=' | '.join(z.get('other_train_pool',[])),other_reliability_training=' | '.join(z.get('risk_training',[])),older_role=' | '.join(z.get('prior_registry',[])),other_forecast_roles=' | '.join(z.get('other_forecast_role',[])),same_name_other_modality_scored=' | '.join(hist[(other,g,canon(f))].get('corrector_score',[])),known_prior_raw_sha=' | '.join(z.get('raw_sha',[])),known_prior_object=' | '.join(z.get('ledger',[]))))
    df=pd.DataFrame(result);df.to_csv(ROOT/'v5_history_files.csv',index=False)
    for ph in ('confirmation','replication'):
        data=df[df.phase==ph].copy();p=V5/f'unified_{ph}_point.csv.gz'
        actual=pd.read_csv(p,usecols=['file','arm','mse','domain','rate','origin','lead'])
        candidates=['neural/mixed/signed/42','neural/mixed/xonly/42','BIV','exact12_42','simple_refit','spectral_history']
        numeric=actual[actual.arm.isin(candidates)].groupby(['domain','file','arm']).mse.mean().unstack('arm')
        for scope,allow in [('published_content_unique',data.v5_content_unique),('no_verified_earlier_corrector_score_or_fit',data.v5_content_unique & ~data.status.isin(['same_content_other_id_corrector','same_file_corrector_score','same_file_corrector_fit'])),('no_verified_other_completed_evaluation',data.v5_content_unique & ~data.status.isin(['same_content_other_id_corrector','same_file_corrector_score','same_file_corrector_fit','same_file_other_evaluation'])),('strict_no_other_fit_pool_or_evaluation',data.v5_content_unique & data.status.eq('only_listed_or_unverified'))]:
            good=data[allow].set_index(['domain','file'])
            for dom in sorted(data.domain.unique()):
                ds=numeric.join(good[['phase']],how='inner').reset_index().query('domain==@dom')
                for b in candidates[1:]:
                    if not len(ds):sumrows.append(dict(phase=ph,scope=scope,domain=dom,baseline=b,files=0));continue
                    A=ds[candidates[0]].to_numpy();B=ds[b].to_numpy();draw=np.random.default_rng(2719).integers(len(A),size=(5000,len(A)));lo,hi=np.quantile(100*(1-A[draw].mean(1)/B[draw].mean(1)),[.025,.975]);sumrows.append(dict(phase=ph,scope=scope,domain=dom,baseline=b,files=len(A),wins=int((A<B).sum()),candidate_mse=A.mean(),baseline_mse=B.mean(),gain=100*(1-A.mean()/B.mean()),lo=lo,hi=hi))
    pd.DataFrame(sumrows).to_csv(ROOT/'v5_history_sensitivity.csv',index=False)
    times={};dy=OLD.parent/'DiPred-DY'
    for rel in ('wake_audit/results/record_history.csv','conditional_rollout/results/trajectories.csv.gz','complement/results/hindcast_eval_fresh_deforming_42.csv.gz','complement/results/trajectory_scores.csv.gz','long_piv/results/windows_foil_legacy_dipred_42.csv.gz'):
        times[rel]=subprocess.check_output(['git','log','-1','--format=%H %aI','--','Corrector-no-gt/'+rel],cwd=dy,text=True).strip()
    (ROOT/'history_sources.json').write_text(json.dumps(dict(sources=sources,prior_git=times),indent=2)+'\n')
    print(df.groupby(['phase','modality','status']).size().to_string());print(df.groupby(['phase','v5_content_unique']).size().to_string())
if __name__=='__main__':main()
