"""Retrospective coefficient/coordinate diagnostics. Future values are offline scoring labels only."""
import pandas as pd
import torch
from research.physical_state.data import ROLES, common_windows
from .fit import OUT, tapes
from .spectrum import NC, RANK, Spectrum

@torch.no_grad()
def run(proto):
    spectral = Spectrum(proto, 'spectral')
    context = Spectrum(proto, 'context')
    f = spectral.f
    mask_self = torch.zeros(32,64,dtype=torch.bool,device='cuda')
    for a in (0,16):
        for b in (0,32):
            mask_self[a,b] = True
    mask_self = mask_self.flatten()
    projectors = []
    for index in range(4):
        w = spectral.w[index, NC:].to(torch.complex128)
        _, s, vh = torch.linalg.svd(w,full_matrices=False)
        basis = vh[:RANK]
        _, sr, vr = torch.linalg.svd(w.real,full_matrices=False)
        # Real spatial frequencies see only the real part of this map.
        realbasis = vr[sr > sr.max()*1e-6]
        projectors.append(((basis.mH @ basis).to(torch.complex64),
            (realbasis.T @ realbasis).to(torch.complex64)))
    for role in ('fit',*ROLES):
        uv, rows, pair = tapes(role,proto)
        records = []
        for i,j,h,r,b,p,y in common_windows(uv,pair,proto):
            group = rows[i:i+len(h)]
            q0 = context.issue(h,r,b,p,j,group)
            q1 = spectral.issue(h,r,b,p,j,group)
            target = (y-q0)
            target = (target-target.mean(2,keepdim=True))
            cause = q1-q0
            modes = f.transform(target)
            projected = torch.zeros_like(modes)
            for band,(pc,pr) in enumerate(projectors):
                for mask,proj in [((f.bands==band)&~mask_self,pc),((f.bands==band)&mask_self,pr)]:
                    if mask.any():
                        projected[:,mask] = modes[:,mask] @ proj
            oracle = f.inverse(projected)
            # Two nonconstant temporal cosine modes per velocity channel give four
            # label-independent temporal directions per spatial frequency.
            dct = f.dct[1:3]
            fixed = torch.einsum('bctyx,kt->bckyx',target,dct)
            smooth = torch.einsum('bckyx,kt->bctyx',fixed,dct)
            vals = [target.square(),(target-cause).square(),(target-oracle).square(),
                    cause.square(),target*cause,(target-smooth).square()]
            means = torch.stack([v.double().mean((1,2,3,4)) for v in vals],1)
            for row, values in zip(group,means.cpu().tolist()):
                records.append([role,proto,row['file'],row['start'],j+1,*values])
        pd.DataFrame(records,columns=['role','protocol','file','start','block','context',
            'actual','oracle','issued_energy','target_dot_issued','fixed_cosine_oracle']).to_csv(
                OUT/f'observability-{role}-{proto}.csv.gz',index=False)
        print(role,proto,flush=True)

if __name__=='__main__':
    for proto in 'AB':
        run(proto)
