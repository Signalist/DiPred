"""Bounded HTTP reader for ZIP64 directories and separately authorized MAT members."""
import struct
import time
import zlib
import zipfile
import requests

def bounded(url,start,length,size):
    assert 0<=start<start+length<=size
    end=start+length-1
    for trial in range(4):
        try:
            headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'}
            with requests.get(url,headers=headers,params={'metadataRange':f'{start}-{end}'},stream=True,timeout=(7,20)) as r:
                if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end}/{size}':raise ValueError((r.status_code,r.headers.get('Content-Range')))
                data=r.raw.read(length);assert len(data)==length;return data
        except (requests.RequestException,ValueError,AssertionError):
            if trial==3:raise
            time.sleep(trial+.3)

def entries(url,size):
    end=bounded(url,size-22,22,size);magic,disk,cdisk,nlocal,n,csize,offset,comment=struct.unpack('<4s4H2IH',end)
    assert magic==b'PK\x05\x06' and disk==cdisk==0 and nlocal==n and comment==0
    if offset==0xffffffff or csize==0xffffffff:
        locator=bounded(url,size-42,20,size);magic,disk,zpos,nd=struct.unpack('<4sIQI',locator);assert magic==b'PK\x06\x07' and disk==0 and nd in (0,1)
        zhead=struct.unpack('<4sQ2H2I4Q',bounded(url,zpos,56,size));assert zhead[0]==b'PK\x06\x06' and zhead[4:6]==(0,0) and zhead[6]==zhead[7];n,csize,offset=zhead[-3:]
        assert offset+csize==zpos
    assert csize<1000000;data=bounded(url,offset,csize,size);i=0;out=[]
    while i<len(data):
        v=struct.unpack_from('<4s6H3I5H2I',data,i);magic,_,_,flags,method,_,_,crc,cs,us,nl,el,cl,_,_,_,loc=v
        assert magic==b'PK\x01\x02';pos=i+46
        fn=data[pos:pos+nl].decode('utf8' if flags&2048 else 'cp437');zi=zipfile.ZipInfo(fn);zi.file_size=us;zi.compress_size=cs;zi.header_offset=loc;zi.extra=data[pos+nl:pos+nl+el];zi._decodeExtra()
        out.append(dict(name=fn,method=method,crc32=crc,size=zi.file_size,compressed=zi.compress_size,header=zi.header_offset));i=pos+nl+el+cl
    assert n==len(out);return out

def data_start(url,size,r):
    header=bounded(url,r['header'],30,size);v=struct.unpack('<4s5H3I2H',header);assert v[0]==b'PK\x03\x04' and v[3]==r['method'];return r['header']+30+v[-1]+v[-2]

def coordinate(url,size,r):
    assert r['name'].replace('\\','/').split('/')[-1].lower() in ('x.mat','y.mat','t.mat') and r['size']<2000000
    start=data_start(url,size,r);data=bounded(url,start,r['compressed'],size);val=zlib.decompress(data,-15) if r['method']==8 else data
    assert len(val)==r['size'] and zlib.crc32(val)==r['crc32'];return val
