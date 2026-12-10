from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
TRANSFER=HERE.parents[1]/'transferable_residuals'
HISTORY=TRANSFER/'reference'/'history_adapt'
for p in [TRANSFER,HISTORY,TRANSFER/'mean'/'reference_reliability']:
    if str(p) not in sys.path:sys.path.insert(0,str(p))
