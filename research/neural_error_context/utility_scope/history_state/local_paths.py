from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
V5=ROOT.parents[1]
MIX=V5/'signed/mixed_source'
for directory in (V5,V5/'signed',MIX):
    if str(directory) not in sys.path:sys.path.insert(0,str(directory))
from io_mixed import get as cached, torch, device
from fit_mixed import probabilities
ROLES=('fit','sim_fit','source_selection','sim_validation')
def get(role):
    if role not in ROLES:raise ValueError('Restricted to registered source splits')
    return cached(role)
