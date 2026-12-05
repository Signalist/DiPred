from pathlib import Path
import hashlib,json,torch
from train_controls import data,weights
HERE=Path(__file__).resolve().parent
CONTROLS=HERE.parent/'controls'
ALLOWED=('fit','sim_fit','source_selection','sim_validation')
def source(role):
    if role not in ALLOWED:raise ValueError('source roles only')
    return data(role)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
