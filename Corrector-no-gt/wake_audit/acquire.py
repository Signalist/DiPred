"""Retrieve sealed archives as opaque bytes. No velocity decoder is imported."""
import argparse
import json
from pathlib import Path
from types import FunctionType
from complement import facility_data

def acquire(folder, workers):
    catalog = json.loads((Path(__file__).parent/'results/catalog.json').read_text())['files']
    cases = {r['case']:(r['file_id'],r['md5']) for r in catalog if r['role']=='sealed'}
    sizes = {r['case']:r['size'] for r in catalog if r['case'] in cases}
    # Reuse the earlier verified-range transport without changing its published five-case catalog.
    env = dict(facility_data.fetch.__globals__, CASES=cases, SIZES=sizes)
    transport = FunctionType(facility_data.fetch.__code__, env)
    transport(folder,workers)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path);p.add_argument('--workers',type=int,default=15)
    args=p.parse_args()
    acquire(args.folder,args.workers)
