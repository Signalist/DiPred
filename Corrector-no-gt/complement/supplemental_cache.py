"""Verify the registered cadence once and pass the original identity keys to the shared Arrow loader."""
import sys
from concurrent.futures import ThreadPoolExecutor
from .data import OUT,prepare,save,write_record
from .followup import verify
def build(tag):
    rows=verify()['roles'][tag]
    meta=prepare(rows[0]['domain'],rows[0]['kind'])
    source=[]
    for r in rows:
        real=meta[r['file']]
        if real['shape'][0]!=r['frames'] or real['dt']!=r['dt']:raise ValueError(r['file'])
        identity={k:r[k] for k in ('domain','kind','file','re')}
        source.append((identity,real))
    with ThreadPoolExecutor(max_workers=3) as workers:info=list(workers.map(write_record,source))
    save(OUT/f'data_followup_{tag}.json',info)
    print(tag,len(info),flush=True)
if __name__=='__main__':build(sys.argv[1])
