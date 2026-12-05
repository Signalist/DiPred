"""Inspect official redirects and error metadata without recording bearer URLs."""
from pathlib import Path
import json,struct,time,datetime
from urllib.parse import urlsplit,parse_qs
from concurrent.futures import ThreadPoolExecutor
import xml.etree.ElementTree as ET
import requests
HERE=Path(__file__).resolve().parent.parent

def request(url,params,headers):
    r=requests.get(url,params=params,headers=headers,allow_redirects=False,timeout=(10,20)); print('api',r.status_code,r.headers.get('Date'),r.headers.get('Age'),flush=True);assert r.is_redirect
    dest=r.headers['Location'];loc=urlsplit(dest);qs=parse_qs(loc.query);print('object',loc.hostname,qs.get('X-Amz-Date'),qs.get('X-Amz-Expires'),flush=True)
    with requests.get(dest,headers=headers,stream=True,timeout=(10,20)) as o:
        report={'status':o.status_code,'range':o.headers.get('Content-Range'),'date':o.headers.get('Date'),'access':None}
        if o.status_code>=400:
            body=o.raw.read(4096)
            try:tree=ET.fromstring(body);report['access']={k:tree.findtext(k) for k in ('Code','Message','Expires','ServerTime')}
            except ET.ParseError:report['access']=body.decode(errors='replace')[:80]
        print(report,flush=True);return o.status_code

def main():
    r=json.loads((HERE/'reservation.json').read_text())['records'][1];a=r['members']['U'];url='https://dataverse.no/api/access/datafile/'+str(r['file_id']);size=r['file_bytes'];h=a['header']
    start=h+30+len(a['name'].encode());print('range diagnostic in registered U compressed member',r['file'],flush=True)
    folder=Path('/tmp/dipred-utility-scope-cohorts/ntnu_source')/Path(r['file']).stem/'U.mat.parts';off=next(i for i in range(0,a['compressed'],4<<20) if not (folder/str(i)).exists());start+=off;end=start+min(4<<20,a['compressed']-off)-1
    hdr={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'}
    for q in [{'metadataRange':f'{start}-{end}'},{'registeredTransfer':str(time.time_ns())}]:
        print('query family',list(q),flush=True)
        try:request(url,q,hdr)
        except Exception as ex:print('failed',type(ex).__name__,flush=True)
if __name__=='__main__':main()
