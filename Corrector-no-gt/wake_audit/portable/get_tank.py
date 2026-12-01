import argparse
import json
from pathlib import Path
from types import FunctionType
from complement import facility_data

if __name__ == "__main__":
    ap=argparse.ArgumentParser(description="Acquire public raw archives and verify their publisher MD5.")
    ap.add_argument("role", choices=("historical","sealed"))
    ap.add_argument("folder", type=Path)
    ap.add_argument("--workers",type=int,default=8)
    a=ap.parse_args()
    items=json.loads((Path(__file__).parent/"wake_audit/results/catalog.json").read_text())["files"]
    selected=[r for r in items if r["role"]==a.role]
    scope=dict(facility_data.fetch.__globals__,CASES={r["case"]:(r["file_id"],r["md5"]) for r in selected},
               SIZES={r["case"]:r["size"] for r in selected})
    FunctionType(facility_data.fetch.__code__,scope)(a.folder,a.workers)
