"""Reserve released COMSOL trajectories by reading object metadata and TFRecord framing only."""
import base64,hashlib,json,struct,time
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parent
OBJECT='https://www.googleapis.com/storage/v1/b/dm-meshgraphnets/o/cylinder_flow%2Ftest.tfrecord'
META='https://storage.googleapis.com/dm-meshgraphnets/cylinder_flow/meta.json'

def crc32c(buf):
    v=0xffffffff
    for b in buf:
        v^=b
        for _ in range(8):v=(v>>1)^((0x82f63b78) if v&1 else 0)
    return v^0xffffffff

def masked_crc(b):
    c=crc32c(b);return (((c>>15)|(c<<17))+0xa282ead8)&0xffffffff

def run():
    ss=requests.Session();meta=ss.get(META,timeout=12).json();assert meta['simulator']=='comsol' and meta['trajectory_length']==600 and meta['dt']==.01
    obj=ss.get(OBJECT,timeout=12).json();assert obj['generation']=='1622065371731707';n=int(obj['size']);link=obj['mediaLink'];rows=[]
    def header(pos,amount):
        for trial in range(4):
            try:
                end=pos+amount-1
                with ss.get(link+'&framing='+str(pos),headers={'Range':f'bytes={pos}-{end}','Accept-Encoding':'identity'},stream=True,timeout=(7,15)) as req:
                    assert req.status_code==206 and req.headers.get('Content-Range')==f'bytes {pos}-{end}/{n}'
                    b=req.raw.read(amount);assert len(b)==amount;return b
            except (requests.RequestException,AssertionError):
                if trial==3:raise
                time.sleep(trial+.4)
    off=0;before=None
    while off<n:
        # Read prior CRC and next frame length in one roundtrip, always outside protobuf payloads.
        h=header(0,12) if off==0 else header(off-4,16)
        if off:rows[-1]['publisher_payload_crc32c_masked']=struct.unpack('<I',h[:4])[0];h=h[4:]
        length,c=struct.unpack('<QI',h);assert masked_crc(h[:8])==c and 100000<=length<=100000000
        rows.append(dict(record=len(rows),header_offset=off,payload_offset=off+12,payload_bytes=length));off+=12+length+4
        if len(rows)%10==0:print(len(rows),off,flush=True)
    assert off==n and len(rows)==100
    rows[-1]['publisher_payload_crc32c_masked']=struct.unpack('<I',header(n-4,4))[0]
    eligible=sorted(rows,key=lambda r:hashlib.sha256(f"dipred/prospective-cylinder/1/{r['record']}".encode()).digest());chosen=sorted(eligible[:8],key=lambda r:r['record']);reserved=sorted(r['record'] for r in eligible[8:]);assert len(reserved)==92
    out=dict(dataset='MeshGraphNets cylinder_flow, official release',object_identity=obj,feature_schema=meta,source='https://github.com/google-deepmind/deepmind-research/tree/master/meshgraphnets',record_count=100,selection='First eight record indices under ascending SHA256 of fixed namespace and native integer ID. One file container carries 100 independent test trajectory records; never count it as 100 released files. Reynolds/velocity distribution across records unknown until later issue and source metadata.',selected=[dict(**r,origins=[0,560]) for r in chosen],reserved_record_indices=reserved,fares='One original native four-denoise forecast per observation window, compare at original 0.01 step; verify mesh geometry and conservative projection before scoring. No velocity, pressure, or mesh payload read for registration.',license='Publisher explicitly offers download for the benchmark and example evaluation. Dataset-specific license absent in download metadata and official dataset README, repository code license Apache-2.0. No redistribution of upstream fields.')
    p=ROOT/'mesh_reservation.json';data=json.dumps(out,indent=2)+'\n';assert not p.exists() or p.read_text()==data;p.write_text(data);print('registered',[(r['record'],r['payload_bytes']) for r in chosen],hashlib.sha256(data.encode()).hexdigest(),flush=True)
if __name__=='__main__':run()
