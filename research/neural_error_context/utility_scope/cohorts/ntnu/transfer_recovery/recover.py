"""Resume the frozen NTNU members using one official file grant per archive and bounded public reads."""
import argparse,datetime,hashlib,json,os,struct,sys,time,zlib
from pathlib import Path
from urllib.parse import urlsplit
import requests
HERE=Path(__file__).resolve().parent;NTNU=HERE.parent;sys.path.insert(0,str(NTNU));sys.path.insert(0,str(NTNU.parent));PREF=4<<20
from new_panel import verified
from velocity_sources import RAW
from coordinate_transport import present,stage_axes

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def crc_file(path):
    c=0
    with path.open('rb') as f:
        for a in iter(lambda:f.read(PREF),b''):c=zlib.crc32(a,c)
    return c

def inventory():
    plan=json.loads((NTNU/'reservation.json').read_text())['records'];out=[]
    for rec in plan:
        folder=RAW/Path(rec['file']).stem
        for k in 'UV':
            m=rec['members'][k];dst=folder/(k+'.mat');s=[];parts=dst.with_suffix('.mat.parts')
            if parts.is_dir():s=[i for i in range(0,m['compressed'],PREF) if (parts/str(i)).is_file() and (parts/str(i)).stat().st_size==min(PREF,m['compressed']-i)]
            good=dst.is_file() and dst.stat().st_size==m['size'] and crc_file(dst)==m['crc32'];out.append(dict(file=rec['file'],component=k,complete_crc=good,partial_compressed=sum(min(PREF,m['compressed']-i) for i in s),publisher_compressed=m['compressed']))
    return out

def progress(status):
    report=inventory();verified_files=sum(all(r['complete_crc'] for r in report if r['file']==a) for a in set(r['file'] for r in report));print(now(),status,'complete_archives',verified_files,'components',sum(r['complete_crc'] for r in report),'verified-length partial bytes',sum(r['partial_compressed'] for r in report),flush=True);out=dict(time=now(),status=status,archives=verified_files,components=report);out['archives_with_coordinate_triplets']=sum(present(a) for a in json.loads((NTNU/'reservation.json').read_text())['records']);tmp=HERE/'state.partial';tmp.write_text(json.dumps(out,indent=2)+'\n');tmp.replace(HERE/'state.json')

class Cooldown(Exception): pass
class Denied(Exception): pass
class Expired(Exception): pass

def grant(session,r):
    endpoint='https://dataverse.no/api/access/datafile/'+str(r['file_id'])
    with session.get(endpoint,allow_redirects=False,stream=True,timeout=(10,25)) as res:
        status=res.status_code;server=res.headers.get('Server','');retry=res.headers.get('Retry-After','');loc=res.headers.get('Location')
        print(now(),'public file grant',r['file_id'],status,server,'retry-after',retry,flush=True)
        if status in (301,302,303,307,308) and loc:
            p=urlsplit(loc);assert p.scheme=='https' and p.hostname and p.hostname.endswith('.educloud.no') and '/10.18710/ZZPUNJ/' in p.path;return loc
        if status in (429,502,503,504) or (status==403 and 'Application-Gateway' in server):raise Cooldown(f'upstream {status} {server}; retry-after {retry}')
        if status in (401,403):raise Denied(f'Public endpoint declined access: {status}')
        raise Cooldown('Unexpected official response '+str(status))

def public_range(session,url,start,length,size):
    h={'Range':f'bytes={start}-{start+length-1}','Accept-Encoding':'identity'}
    with session.get(url,headers=h,stream=True,timeout=(12,75)) as res:
        if res.status_code in (401,403):
            reason=res.raw.read(2048).decode(errors='replace').lower()
            if 'expired' in reason:raise Expired('Previously issued public URL expired')
            raise Denied('Object store declined the issued signed request, HTTP '+str(res.status_code))
        if res.status_code in (429,502,503,504):raise Cooldown('Object busy '+str(res.status_code))
        expected=f'bytes {start}-{start+length-1}/{size}'
        if res.status_code!=206 or res.headers.get('Content-Range')!=expected:raise Cooldown('Content-range mismatch on official object; no response bytes saved')
        data=res.raw.read(length);assert len(data)==length;return data

def stage(session,url,rec,k):
    m=rec['members'][k];root=RAW/Path(rec['file']).stem;root.mkdir(exist_ok=True,parents=True);dst=root/(k+'.mat')
    if dst.is_file() and dst.stat().st_size==m['size'] and crc_file(dst)==m['crc32']:return
    total=m['compressed'];size=rec['file_bytes'];head=public_range(session,url,m['header'],30,size);u=struct.unpack('<4s5H3I2H',head);assert u[0]==b'PK\x03\x04' and u[3]==m['method'];start=m['header']+30+u[-1]+u[-2];idx=list(range(0,total,PREF));parts=root/(k+'.mat.parts');parts.mkdir(exist_ok=True)
    missing=[off for off in idx if not (parts/str(off)).is_file() or (parts/str(off)).stat().st_size!=min(PREF,total-off)]
    while missing:
        first=missing.pop(0);segment=[first]
        while len(segment)<4 and missing and missing[0]==segment[-1]+PREF:segment.append(missing.pop(0))
        n=sum(min(PREF,total-o) for o in segment);block=public_range(session,url,start+first,n,size)
        for off in segment:
            count=min(PREF,total-off);tmp=parts/(str(off)+'.recovery_partial');tmp.write_bytes(block[off-first:off-first+count]);tmp.replace(parts/str(off))
        print(now(),'original',rec['file'],k,'complete compressed offset',segment[-1],flush=True)
    dec=zlib.decompressobj(-15) if m['method']==8 else None;c=0;dest=dst.with_suffix('.recovery_partial')
    with dest.open('wb') as f:
        for off in idx:
            inp=(parts/str(off)).read_bytes();buf=dec.decompress(inp) if dec else inp;c=zlib.crc32(buf,c);f.write(buf)
        if dec:
            tail=dec.flush();c=zlib.crc32(tail,c);f.write(tail);assert dec.eof
    if dest.stat().st_size!=m['size'] or c!=m['crc32']:raise ValueError('Publisher CRC or uncompressed size mismatch; original partials retained for repair')
    dest.replace(dst);print(now(),'verified',rec['file'],k,m['size'],hex(c),flush=True)

def main():
    a=argparse.ArgumentParser();a.add_argument('--status',action='store_true');a.add_argument('--attempts',type=int,default=3);a.add_argument('--initial-delay',type=int,default=0);opt=a.parse_args();lock=verified('ntnu');print('binding',lock,flush=True);progress('issued-data transfer in progress')
    if opt.status:return
    if opt.initial_delay:time.sleep(opt.initial_delay)
    plan=json.loads((NTNU/'reservation.json').read_text())['records'];session=requests.Session();session.headers.update({'User-Agent':'DiPred-research-cohort/1.0 public archival evaluation'})
    attempt=0
    while attempt<opt.attempts:
        current=inventory();by={(r['file'],r['component']):r for r in current};pending=[r for r in plan if any(not by[r['file'],k]['complete_crc'] for k in 'UV')]
        pending.extend(r for r in plan if r not in pending and not present(r))
        if not pending:progress('complete: sixteen publisher-CRC-verified components and twenty-four preregistered coordinate files');return
        # First finish near-complete components already staged by the frozen loader.
        try:
            for rec in pending:
                url=grant(session,rec)
                stage_axes(session,url,rec,public_range)
                for k in 'UV':
                    if not by[rec['file'],k]['complete_crc']:stage(session,url,rec,k)
                progress('an original archive and coordinates completed');attempt=0
            progress('complete: sixteen publisher-CRC-verified components and twenty-four preregistered coordinate files');return
        except (Cooldown,Expired,requests.RequestException) as e:
            attempt+=1;progress('waiting for public service: '+(str(e) if isinstance(e,(Cooldown,Expired)) else type(e).__name__))
            if attempt==opt.attempts:break
            time.sleep(120*2**(attempt-1))
        except Denied as e:
            progress('public access denied; stopped: '+str(e));raise SystemExit(3)
    raise SystemExit(2)
if __name__=='__main__':main()
