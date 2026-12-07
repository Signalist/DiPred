"""Verify disjoint windows and trace inherited normalization to the parent training set."""
from collections import Counter
import numpy as np
from ..paths import CACHE, HERE, PROTOCOL, ROOT, SOURCE, digest, load, save, sha

def main():
    registry=load(PROTOCOL/'episodes.json')
    original={r['file'] for r in load(ROOT/'research/horizon_scale/results/fit-cache.json')['files']}
    starts=Counter();overlap=Counter();seen=set();files=set()
    for left,right in zip(registry[::2],registry[1::2]):
        assert left['file']==right['file'] and (left['start'],right['start'])==(0,200)
        key=(left['domain'],left['file'])
        assert key not in files
        files.add(key)
        overlap[left['stage']]+=int(left['file'] in original)
        y=np.load(SOURCE/'.cache'/left['archive']/left['velocity'],mmap_mode='r')
        assert y.shape==(1,10,2,20,32,64)
        assert sha(np.ascontiguousarray(y[0,-1]).tobytes())==right['initial']
        assert abs(right['issue_time']-left['issue_time']-200*left['dt'])<1e-8
        for row in (left,right):
            folder=CACHE/'observations'/row['initial']
            starts[row['stage']]+=1
            hashes=load(folder/'hashes.json')
            for j,key in enumerate([row['initial']]+hashes):
                p=folder/'initial.npy' if j==0 else folder/f'y{j-1}.npy'
                if j:assert digest(p)==key
                signature=sha(np.ascontiguousarray(np.load(p)).tobytes())
                assert signature not in seen
                seen.add(signature)
    save(HERE/'results/data-audit.json',dict(files=len(files),episodes=starts,unique_physical_20_frame_blocks=len(seen),
         predecessor_window_10_matches_next_initial=len(registry)//2,old_normalization_train_overlap_files=overlap,
         normalization_hash=digest(ROOT/'research/horizon_scale/results/norm.json'),
         note='Parent Conv means/SD and initial weights are inherited. The new decoder uses a fixed 0.02 physical unit.'))

if __name__=='__main__':main()
