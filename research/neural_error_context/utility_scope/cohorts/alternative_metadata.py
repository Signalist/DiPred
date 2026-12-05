"""Verify the Cambridge archive directory and README using only metadata byte ranges."""
import hashlib,json
from pathlib import Path
from piv_catalog import inspect_zip,member
ROOT=Path(__file__).resolve().parent
u='https://api.repository.cam.ac.uk/server/api/core/bitstreams/51ff899f-4920-4eba-a45f-5443947d1748/content';n=1351560391
out=dict(repository='10.17863/CAM.37305',Cambridge_blob='51ff899f-4920-4eba-a45f-5443947d1748',size=n,publisher_md5='741bce55204fdb910d38db0132baef9f',counted_for_scoring=False)
try:
    fs=inspect_zip(u,n)
    out['member_count']=len(fs);out['top_prefix_counts']={}
    for r in fs:
        nm=r['name'].split('/');key='/'.join(nm[:min(len(nm)-1,2)])
        out['top_prefix_counts'][key]=out['top_prefix_counts'].get(key,0)+1
    docs=[r for r in fs if 'readme' in r['name'].lower() and not r['name'].endswith('/')]
    out['metadata_documents']=[r['name'] for r in docs]
    for r in docs:
        if '__MACOSX' not in r['name'] and r['size']<512000 and r['name'].lower().endswith(('.txt','.md','.pdf','.rtf')):
            val=member(u,n,r)
            if r['name'].lower().endswith('.pdf'):
                import tempfile,subprocess
                with tempfile.NamedTemporaryFile(suffix='.pdf') as f:
                    f.write(val);f.flush();txt=subprocess.check_output(['pdftotext',f.name,'-']).decode()
            else:txt=val.decode('utf8',errors='replace')
            out['verified_document']={'name':r['name'],'sha256':hashlib.sha256(val).hexdigest(),'size':len(val)}
            out['tokens_present']={k:k.lower() in txt.lower() for k in ('Uavg.dat','Vavg.dat','800  Hz','1200 Hz','masked in one of the runs')}
            print('metadata only',out['verified_document'],out['tokens_present'],flush=True)
except Exception as e:out['metadata_error']=str(e)
print(out)
(ROOT/'cambridge_metadata.json').write_text(json.dumps(out,indent=2)+'\n')
