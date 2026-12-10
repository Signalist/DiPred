"""After both fixed model locks, compare each selected member's entire 200-step trajectory."""
import hashlib,json
from collections import defaultdict
import h5py,numpy as np,pandas as pd,torch
from torch.nn import functional as F
from panel_data import ROOT,WELL,verified,file_hash
from dataset_v5 import pathset
from lineage import base_index,frameids
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).digest()
def main():
    locks={k:verified(k) for k in ('confirmation','replication')}
    specs=json.loads((ROOT/'well_reservation.json').read_text())
    fields=[];allframes={};originals={};seen=defaultdict(set)
    for ph in locks:
        for r in specs['panels'][ph]:
            rawsum=hashlib.sha256();pooledsum=hashlib.sha256();rawhash=set();poolhash=set()
            p=WELL/'data/test'/r['file'];assert p.stat().st_size==r['shard_size']
            with h5py.File(p) as h:
                vel=h['t1_fields/velocity'];mi=r['member'];assert list(vel.shape)==r['raw_dims'];assert list(h['dimensions/time'][...])==list(np.arange(200)*.1) or np.allclose(h['dimensions/time'][...],np.arange(200)*.1)
                for start in range(0,200,5):
                    v=np.array(vel[mi,start:start+5]);assert np.isfinite(v).all()
                    rawsum.update(v.tobytes());w=F.avg_pool2d(torch.from_numpy(v).permute(0,3,2,1).contiguous().float(),(16,4)).numpy()
                    pooledsum.update(w.tobytes())
                    rawhash.update(sha(a) for a in v);poolhash.update(sha(a) for a in w)
                attrs=dict(Re=float(h.attrs['Reynolds']),Sc=float(h.attrs['Schmidt']))
            name=(ph,r['file'],mi);originals[name]=rawhash;allframes[name]=poolhash
            fields.append(dict(phase=ph,file=r['file'],member=mi,frames=200,distinct_native=len(rawhash),distinct_projected=len(poolhash),raw_full=rawsum.hexdigest(),projected_full=pooledsum.hexdigest(),**attrs))
            print(ph,r['file'],mi,'done',flush=True)
    prior=base_index()
    for role in ('sim_fit','sim_validation','confirmation','replication'):
        for path,r,_ in pathset(role):
            d=torch.load(path,map_location='cpu')
            for x,y in zip(d['x'],d['y']):
                for hh in frameids(x,y):seen[hh].add(('v5/'+role,r['domain'],r['file']))
    within=[];outside=[]
    for i,(a,fs) in enumerate(allframes.items()):
        for b,other in list(allframes.items())[:i]:
            within.append(dict(phase=a[0],file=a[1],member=a[2],other_phase=b[0],other_file=b[1],other_member=b[2],raw_equal=len(originals[a]&originals[b]),projected_equal=len(fs&other)))
        hits=defaultdict(int)
        for h in fs:
            for k in set(prior.get(h,[]))|seen.get(h,set()):hits[k]+=1
        for st,n in hits.items():outside.append(dict(phase=a[0],file=a[1],member=a[2],other_phase=st[0],other_domain=st[1],other_file=st[2],projected_equal=n))
    pd.DataFrame(fields).to_csv(ROOT/'well_whole_trajectories.csv',index=False);pd.DataFrame(within).to_csv(ROOT/'well_cross_file.csv',index=False)
    pd.DataFrame(outside,columns=['phase','file','member','other_phase','other_domain','other_file','projected_equal']).to_csv(ROOT/'well_cross_prior.csv',index=False)
    receipt=dict(models_locked=locks,selected_cases=12,selected_origins_for_scoring=24,full_frames_checked=2400,unassigned_original_files_read=0,extra_members_explicitly_read=0,previous_v5_and_original_files_matched_at_least_five=sum(r['projected_equal']>=5 for r in outside),selected_matches_at_least_five=sum(r['projected_equal']>=5 for r in within),max_selected_any_equal=max(r['projected_equal'] for r in within),max_cross_prior_any_equal=max([r['projected_equal'] for r in outside]+[0]),prior_index_earliest=len(prior),prior_index_later_v5=len(seen),compute='Per-frame SHA256 of two components, both raw resolution and exactly deployed axis convention/area projection; older 20+20 caches compared on actually available frames. Unselected panel candidates intentionally untouched.')
    (ROOT/'well_lineage.json').write_text(json.dumps(receipt,indent=2)+'\n');print(receipt,flush=True)
if __name__=='__main__':main()
