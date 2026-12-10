"""Fetch registered wave-channel members after binding, checking publisher CRC before inference."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from cohorts.ntnu.new_panel import HERE,verified
from velocity_sources import RAW,read_member_verified

def main():
    print('binding',verified('ntnu'),flush=True)
    records=json.loads((HERE/'reservation.json').read_text())['records']
    def fetch(record):
        url='https://dataverse.no/api/access/datafile/'+str(record['file_id'])
        for component in 'UV':
            f=read_member_verified(url,record['file_bytes'],record['members'][component],RAW/Path(record['file']).stem)
            print(record['file'],component,f.stat().st_size,flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(fetch,records))
if __name__=='__main__':main()
