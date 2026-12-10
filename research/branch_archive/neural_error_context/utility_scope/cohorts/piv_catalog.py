"""Read publisher file metadata and selected README bytes from a ZIP. Never read a velocity member."""
import hashlib,json,struct,zlib
from urllib.parse import urlsplit
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parent
def bounded(url,start,stop,size):
    r=requests.get(url,headers={'Range':f'bytes={start}-{stop}','Accept-Encoding':'identity'},params={'range_id':f'{start}-{stop}'},stream=True,timeout=12)
    try:
        assert r.status_code==206 and r.headers.get('Content-Range')==f'bytes {start}-{stop}/{size}',(r.status_code,r.headers.get('Content-Range'),r.url[:100])
        data=r.raw.read(stop-start+1)
        assert len(data)==stop-start+1
        return data
    finally:r.close()
def inspect_zip(url,size):
    e=bounded(url,size-22,size-1,size)
    magic,disk,cdisk,nlocal,n,size_cd,offset,comment=struct.unpack('<4s4H2IH',e);assert magic==b'PK\x05\x06' and comment==0 and size_cd<3_000_000
    cd=bounded(url,offset,offset+size_cd-1,size);files=[]
    j=0
    while j<len(cd):
        v=struct.unpack_from('<4s6H3I5H2I',cd,j)
        _,_,_,flags,method,_,_,crc,cs,us,nl,el,cl,_,_,_,loc=v
        assert cd[j:j+4]==b'PK\x01\x02'
        name=cd[j+46:j+46+nl].decode('utf8' if flags&2048 else 'cp437')
        files.append(dict(name=name,compressed=cs,size=us,method=method,crc32=crc,header=loc));j+=46+nl+el+cl
    assert len(files)==n
    return files
def member(url,size,r):
    header=bounded(url,r['header'],r['header']+29,size);fmt=struct.unpack('<4s5H3I2H',header);assert fmt[0]==b'PK\x03\x04'
    start=r['header']+30+fmt[-1]+fmt[-2]
    data=bounded(url,start,start+r['compressed']-1,size)
    val=zlib.decompress(data,-15) if r['method']==8 else data
    assert len(val)==r['size'] and zlib.crc32(val)==r['crc32'];return val
def run():
    api='https://data.mendeley.com/public-api/datasets/jfjz6zfxwg/files?folder_id=root&version=1'
    r=requests.get(api,timeout=12);r.raise_for_status();details=r.json()[0]['content_details'];url=details['download_url'];size=details['size']
    records=inspect_zip(url,size)
    chosen=[x for x in records if 'cylinder_wake_velocity' in x['name'].lower() and x['name'].lower().endswith('.mat')]
    texts=[x for x in records if x['name'].lower().endswith('metadata_cylinder_wake_2d_piv.txt')];assert len(texts)==len(chosen)==1
    doc=member(url,size,texts[0]).decode('utf-8-sig')
    print(doc)
    (ROOT/'seoul_source_metadata.txt').write_text(doc)
    out=dict(dataset='10.17632/jfjz6zfxwg.1',license='CC BY 4.0',authors=['Kwanho Ree','Jin Hwan Hwang'],url=url,archive_sha256=details['sha256_hash'],archive_size=size,selected=chosen[0],metadata=texts[0],metadata_sha=hashlib.sha256(doc.encode()).hexdigest(),metadata_only=True)
    (ROOT/'seoul_source.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run()
