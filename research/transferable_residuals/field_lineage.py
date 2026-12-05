"""Content lineage sensitivity for aliases and offset windows, before comparing outcome metrics."""
import hashlib
import json
from collections import defaultdict
import pandas as pd
import torch
from campaign_tables import paired
from external_data import ROOT,CACHE
from fit_state import load_split
from transfer import ROOT as PREVIOUS,CACHE as PREVIOUS_CACHE

def signatures(x,y):
    sequence=torch.cat((x,y),1).permute(1,0,2,3).contiguous().numpy()
    frames=[hashlib.sha256(z.tobytes()).digest() for z in sequence]
    return {hashlib.sha256(b''.join(frames[i:i+5])).digest() for i in range(36)}

def run():
    known=defaultdict(set);collisions=[];identity=[]
    def register(phase,domain,name,signs,origins):
        fileid=(phase,domain,name)
        found=defaultdict(int)
        for s in signs:
            for ref in known[s]:found[ref]+=1
        for s in signs:known[s].add(fileid)
        if phase in ('confirm','reserve','foil','settings','paired'):
            identity.append(dict(phase=phase,split=domain,file=name,origins=len(origins),unique_content_in_sequence=not found))
            for ref,count in sorted(found.items()):collisions.append(dict(phase=phase,split=domain,file=name,previous_phase=ref[0],previous_domain=ref[1],previous_file=ref[2],identical_five_frame_sequences=count))
    # Pool windows within a source file so overlapping starts never count as replications.
    from state_data import CACHE as SOURCE
    for role in ('fit','source_selection','development','historical'):
        if not (SOURCE/(role+'.pt')).exists():continue
        d=load_split(role);grouped=defaultdict(set)
        for x,y,m in zip(d['x'],d['y'],d['rows']):grouped[m['file']].update(signatures(x,y))
        for f,signs in grouped.items():register('source_'+role,'source',f,signs,[])
    order=['earlier_campaign','confirm','reserve','foil','settings','paired']
    for phase in order:
        legacy=phase=='earlier_campaign'
        recs=json.loads(((PREVIOUS/'transfer_cache.json') if legacy else (ROOT/f'{phase}_cache.json')).read_text())['rows' if legacy else 'records']
        for r in recs:
            f=(PREVIOUS_CACHE if legacy else CACHE/phase)/r['cache']
            d=torch.load(f,map_location='cpu')
            sig=set().union(*[signatures(x,y) for x,y in zip(d['x'],d['y'])])
            register(phase,r['domain'],r['file'],sig,r['origins'])
    ids=pd.DataFrame(identity);ids.to_csv(ROOT/'field_file_lineage.csv',index=False)
    pd.DataFrame(collisions).to_csv(ROOT/'field_content_matches.csv',index=False)
    for ph in ('settings','paired'):
        keep=ids[(ids.phase==ph)&ids.unique_content_in_sequence][['split','file']]
        raw=pd.read_csv(ROOT/f'{ph}_registered_leads.csv.gz')
        raw.arm=raw.arm.str.replace(r'_\d+$','',regex=True)
        path=pd.read_csv(ROOT/f'{ph}_path_leads.csv.gz')
        raw=pd.concat([raw,path[path.arm=='simple_refit']]).merge(keep,on=['split','file'],validate='many_to_one')
        raw=raw[raw.arm.isin(['learned_risk','no_backtest','simple','simple_refit','strong','biv','empirical','native','linear','mean','last'])]
        records=[]
        for dom,blk in raw.groupby('split'):
            for seg,d in [('all',blk),('first',blk[blk.lead==1]),('first5',blk[blk.lead<=5]),('last5',blk[blk.lead>15])]:
                for m in (['mse','dynamic','lag1','lag4','mean_field'] if seg=='all' else ['mse']):
                    t=d.groupby(['file','arm'])[m].mean().unstack()
                    for base in t:
                        if base!='learned_risk':records.append(dict(split=dom,segment=seg,metric=m,baseline=base,**paired(t.learned_risk,t[base])))
        pd.DataFrame(records).to_csv(ROOT/f'{ph}_content_unique_pairs.csv',index=False)
        radii=pd.read_csv(ROOT/f'{ph}_radius_windows.csv').rename(columns={'domain':'split'})
        cr=radii[radii.arm=='measured'][['split','file','origin','flag']]
        raw=raw.merge(cr,on=['split','file','origin'],validate='many_to_one')
        raw['mode']=raw.split.str.split('_',n=1).str[0] if ph=='paired' else 'real'
        regimes=pd.read_csv(ROOT/f'{ph}_observed_regime.csv')[['split','file','origin','last_wins_on_prefix']]
        raw=raw.merge(regimes,on=['split','file','origin'],validate='many_to_one')
        parts=[]
        for kind,col in [('all',[]),('persistence',['last_wins_on_prefix'])]:
            for keys,b in raw.groupby(['mode','flag',*col]):
                for m in ['mse','dynamic']:
                    t=b.groupby(['split','file','arm'])[m].mean().unstack()
                    for base in ('no_backtest','empirical'):
                        parts.append(dict(mode=keys[0],flag=keys[1],scope=kind,last_wins=keys[2] if col else None,metric=m,baseline=base,**paired(t.learned_risk,t[base])))
        pd.DataFrame(parts).to_csv(ROOT/f'{ph}_content_unique_strata.csv',index=False)
    print(ids.groupby(['phase','split']).unique_content_in_sequence.agg(['size','sum']).to_string())

if __name__=='__main__':run()
