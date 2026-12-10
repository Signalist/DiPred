import requests,concurrent.futures,time,re,json
from urllib.parse import urlsplit,parse_qs
from pathlib import Path
HERE=Path(__file__).resolve().parent.parent
r=json.loads((HERE/'reservation.json').read_text())['records'][1];root='https://dataverse.no/api/';fid=r['file_id'];file_doi=r['archive_id'];sz=r['file_bytes'];head={'Range':f'bytes={sz-22}-{sz-1}','Accept-Encoding':'identity'}
ps=[('version',root+'datasets/:persistentId?persistentId=doi:10.18710/ZZPUNJ',{}),('file_metadata',root+'files/'+str(fid)+'/metadata',{}),('file_plain_id',root+'access/datafile/'+str(fid),{}),('file_range_id',root+'access/datafile/'+str(fid),head),('file_range_doi',root+'access/datafile/:persistentId?persistentId='+file_doi,head),('small_readme',root+'access/datafile/268400',{})]
def prob(t):
 tag,u,header=t
 try:
  with requests.get(u,headers=header,allow_redirects=False,stream=True,timeout=(7,15)) as q:
   out=dict(tag=tag,status=q.status_code,date=q.headers.get('Date'),type=q.headers.get('Content-Type'),server=q.headers.get('Server'),content_range=q.headers.get('Content-Range'),cache=q.headers.get('X-Cache'),via=q.headers.get('Via'))
   loc=q.headers.get('Location');
   if loc:
    u=urlsplit(loc);v=parse_qs(u.query);out.update(host=u.hostname,issued=v.get('X-Amz-Date'),expires=v.get('X-Amz-Expires'))
   if q.status_code>=400:out['error']=re.sub(r'\s+',' ',q.raw.read(2048).decode(errors='replace'))[:470]
   print(json.dumps(out,ensure_ascii=False),flush=True)
 except Exception as e:print(tag,type(e).__name__,flush=True)
with concurrent.futures.ThreadPoolExecutor(4) as p:list(p.map(prob,ps))
