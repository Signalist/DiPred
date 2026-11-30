"""PDF section 3: optimal sign-invariant one-to-one mode matches when the top modes are separated."""
from itertools import permutations
import numpy as np
import pandas as pd
import torch
from flow import Native, fields
from .common import Background, OUT, batches, issue, load_head
from .patches import K, diagnostics, patches, spectral


def similarities(x, scheme, rows, t, output, permutations_ix):
    vals, vec = spectral(patches(x))
    q = vec[..., -K:]
    valid, _, _ = diagnostics(vals, K)
    gaps = (vals[..., 1:] - vals[..., :-1]) / vals[..., -1:].clamp_min(1e-24)
    # All retained directions must be separated from their neighboring eigenvalues.
    min_gap = gaps[..., -K:].amin(-1)
    rng = np.random.default_rng(314)
    while True:
        shuffle = rng.permutation(20)
        if (shuffle != np.arange(20)).all():
            break
    anchor = torch.arange(19, device=q.device)
    for label, idx in [('adj', anchor+1), ('lag10', (anchor+10)%20),
                       ('shuffle', torch.as_tensor(shuffle[:19], device=q.device))]:
        cos2 = (q[:, anchor].transpose(-1,-2) @ q[:,idx]).square()
        similarity = cos2.sum((-2,-1))/K
        matched = cos2[..., torch.arange(K, device=q.device), permutations_ix].mean(-1).amax(-1)
        ordered = cos2.diagonal(dim1=-2,dim2=-1).mean(-1)
        for cutoff in [0., .005, .01, .02]:
            use = (valid[:,anchor] & valid[:,idx] & (min_gap[:,anchor] > cutoff) & (min_gap[:,idx] > cutoff))
            # Store sums and denominators for exact pooling across windows with different valid counts.
            counts = use.sum(1)
            values = torch.stack([counts, (matched*use).sum(1), (ordered*use).sum(1),
                                  (similarity*use).sum(1)],1).cpu().numpy()
            for row, (n, m, o, s) in zip(rows, values):
                output.append(dict(file=row['file'], start=row['start'], first=t+1, field=scheme,
                                   pair=label, min_gap=cutoff, eligible=int(n), total=len(anchor),
                                   matched_sum=m, ordered_sum=o, subspace_sum=s))


@torch.no_grad()
def run():
    native, bg = Native(), Background()
    a, c = load_head('A'), load_head('C')
    permutations_ix = torch.tensor(list(permutations(range(K))), device='cuda')
    out = []
    for rows, x in batches('development', [400,40], 400):
        mu = bg.memory(x)
        for policy, action in [('native', lambda x,h,b,t,m,c: torch.zeros_like(b)),
                               ('analogsplit', lambda x,h,b,t,m,c: c)]:
            path = list(issue(native, bg, x, mu, 400, action))
            y = fields(rows,20,400)
            for t,h,b,base,_ in path:
                residual = y[:,:,t:t+20]-b
                fields_now = {'raw':residual, 'centered':residual-residual.mean(2,keepdim=True),
                              'remaining':residual-base}
                if policy=='analogsplit':
                    fields_now.update(predicted_A=a(x,h,b,t,mu,base), predicted_C=c(x,h,b,t,mu,base))
                for obj, value in fields_now.items():
                    similarities(value, policy+'_'+obj, rows, t, out, permutations_ix)
    pd.DataFrame(out).to_csv(OUT/'matched_modes.csv',index=False)


if __name__=='__main__':
    run()
