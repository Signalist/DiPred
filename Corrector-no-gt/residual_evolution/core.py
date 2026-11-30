from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
OUT, WEIGHTS = ROOT / 'results', ROOT / 'weights'


def head(arm, seed):
    from spatial_subspace.common import HeadWithBackground, WEIGHTS as PREVIOUS
    path = WEIGHTS / f'{arm}_{seed}.pt'
    if not path.exists():
        path = PREVIOUS / path.name
    net = HeadWithBackground().cuda().eval()
    net.load_state_dict(torch.load(path,map_location='cuda'))
    return net
