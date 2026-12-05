"""Stage the last registered wave-channel files with publisher CRC, without touching active partials."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import tempfile
import zlib
from cohorts.ntnu.new_panel import HERE,verified
from velocity_sources import RAW
from range_zip import data_start,bounded

def stage(pair):
    record,comp=pair
    meta=record['members'][comp]
    url='https://dataverse.no/api/access/datafile/'+str(record['file_id'])
    size=record['file_bytes']
    folder=RAW/Path(record['file']).stem
    folder.mkdir(exist_ok=True,parents=True)
    dest=folder/(comp+'.mat')
    if dest.exists():return
    start=data_start(url,size,meta)
    crc=0
    decode=zlib.decompressobj(-15) if meta['method']==8 else None
    with tempfile.NamedTemporaryFile(dir=folder,delete=False) as f:
        tmp=Path(f.name)
        try:
            for off in range(0,meta['compressed'],12<<20):
                n=min(12<<20,meta['compressed']-off)
                data=bounded(url,start+off,n,size)
                block=decode.decompress(data) if decode else data
                crc=zlib.crc32(block,crc);f.write(block)
            if decode:
                block=decode.flush();f.write(block);crc=zlib.crc32(block,crc);assert decode.eof
            assert f.tell()==meta['size'] and crc==meta['crc32']
            f.flush()
            # The authoritative reader independently verifies the cached MAT before use.
            os.replace(tmp,dest)
        finally:
            if tmp.exists():tmp.unlink()
    print(record['file'],comp,meta['size'],crc,flush=True)

if __name__=='__main__':
    print('binding',verified('ntnu'),flush=True)
    rows=json.loads((HERE/'reservation.json').read_text())['records']
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(stage,[(r,c) for r in reversed(rows[4:]) for c in 'UV']))
