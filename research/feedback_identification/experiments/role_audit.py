"""Check the actual first observed histories of registered files across nested roles."""
import json,sys,collections
from pathlib import Path
import numpy as np
study=Path('research/feedback_identification')
sys.path.insert(0,str(study/'eval_protocol'))
from streams import MANIFEST,PACK,sha
groups=collections.defaultdict(list)
for r in MANIFEST['files']:
    h=np.load(PACK/r['role']/r['name']/'0.npy')
    groups[sha(h.tobytes())].append((r['stage'],r['role'],r['name']))
duplicates=[entries for entries in groups.values() if len(entries)>1]
print(json.dumps(dict(trajectories=len(MANIFEST['files']),distinct_H20=len(groups),duplicates=duplicates,
                      cross_stage_duplicates=[v for v in duplicates if len({row[0] for row in v})>1]),indent=2))
