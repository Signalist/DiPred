"""Summarize departure from the nested initialization without publishing private coefficient arrays."""
from .common import *
from .estimator import Estimator

def summarize():
    out=[]
    for seed in SEEDS:
        setup(seed);original=Estimator(seed).prior.cpu().double()
        for name in ('prior_next','prior_support','basis_next','basis_support','basis_direct'):
            folder=RESULTS/'weights/B'/name/str(seed)
            card=load(folder/'fit.json');state=torch.load(folder/'model.pt',map_location='cpu')
            curve=card['curve'];selected=min(curve,key=lambda r:r['inner'])
            row=dict(arm=name,seed=seed,parameters=card['params'],selected_epoch=selected['epoch'],inner_initial=curve[0]['inner'],inner_selected=selected['inner'])
            if 'prior' in state:
                x=state['prior'].double()
                scales=(torch.diagonal(x,dim1=-2,dim2=-1)/torch.diagonal(original,dim1=-2,dim2=-1)).sqrt()
                row.update(relative_prior_change=float((x-original).norm()/original.norm()),median_axis_scale=float(scales.median()),
                           minimum_prior_eigenvalue=float(torch.linalg.eigvalsh(x).min()))
            else:
                w=state['mapping'].double()
                row.update(mapping_rms=float(w.square().mean().sqrt()),mapping_frobenius=float(w.norm()))
            out.append(row)
    pd.DataFrame(out).to_csv(RESULTS/'learned-parameter-summary.csv',index=False)
if __name__=='__main__':summarize()
