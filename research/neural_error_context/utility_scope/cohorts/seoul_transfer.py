"""Stage only compressed public MAT member bytes; the stage command never opens a velocity array."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,json,os,struct,time,zlib
from piv_catalog import bounded
from reserve_panel import ROOT
LOCAL=Path(os.environ.get('DIPRED_UTILITY_SCOPE_CACHE','/tmp/dipred-utility-scope-cohorts'))/'seoul'
def stage():
    m=json.loads((ROOT/'seoul_source.json').read_text());url=m['url'];size=m['archive_size'];r=m['selected']
    LOCAL.mkdir(parents=True,exist_ok=True)
    h=bounded(url,r['header'],r['header']+29,size);v=struct.unpack('<4s5H3I2H',h);assert v[0]==b'PK\x03\x04' and r['method']==8
    start=r['header']+30+v[-1]+v[-2];chunk=4*1024*1024;cs=r['compressed'];ids=list(range(0,cs,chunk))
    def fetch(i):
        n=min(chunk,cs-i);p=LOCAL/f'member-{i}.deflate'
        if p.exists() and p.stat().st_size==n:return
        exc=None
        for repeat in range(4):
            try:
                b=bounded(url,start+i,start+i+n-1,size);tmp=p.with_suffix('.part');tmp.write_bytes(b);tmp.replace(p);return
            except Exception as e:exc=e;time.sleep(.5*2**repeat)
        raise RuntimeError(f'range {i}: {exc}')
    with ThreadPoolExecutor(4) as pool:list(pool.map(fetch,ids))
    receipt=dict(parts=[dict(offset=i,size=(LOCAL/f'member-{i}.deflate').stat().st_size,sha256=hashlib.sha256((LOCAL/f'member-{i}.deflate').read_bytes()).hexdigest()) for i in ids],total=cs,remote_data_start=start,archive_size=size,decoded_speed_fields=0)
    (LOCAL/'compressed_identity.json').write_text(json.dumps(receipt,indent=2)+'\n');return receipt
def open_after_freeze():
    from seoul_issue import verify_seoul
    verify_seoul()
    m=json.loads((ROOT/'seoul_source.json').read_text());receipt=json.loads((LOCAL/'compressed_identity.json').read_text());mat=LOCAL/'D2Q1.mat'
    def valid():
        if not mat.exists() or mat.stat().st_size!=m['selected']['size']:return False
        crc=0
        with mat.open('rb') as f:
            for b in iter(lambda:f.read(4<<20),b''):crc=zlib.crc32(b,crc)
        return crc==m['selected']['crc32']
    if valid():return mat
    decoder=zlib.decompressobj(-15);tmp=mat.with_suffix('.part')
    with tmp.open('wb') as f:
        for part in receipt['parts']:
            b=(LOCAL/f"member-{part['offset']}.deflate").read_bytes();assert hashlib.sha256(b).hexdigest()==part['sha256']
            f.write(decoder.decompress(b))
        f.write(decoder.flush())
    assert decoder.eof;tmp.replace(mat)
    if not valid():raise RuntimeError('Invalid publisher MAT member checksum')
    return mat
if __name__=='__main__':print(json.dumps({k:v for k,v in stage().items() if k!='parts'}))
