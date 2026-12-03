"""Physical per-window, per-lead statistics of all consecutive deployment rounds."""
import numpy as np
import torch
from ..dy_residual.train import residual
from .common import OUT, SCHEDULE, SEEDS, cache, setup, source, write


@torch.no_grad()
def measure(values, cases, model, mean, scale, schedule, tags, fields=None):
    rows = []
    for start in range(0, len(cases), 8):
        h, b, y = (x[start:start+8] for x in values)
        history, base = (h-mean)/scale, (b-mean)/scale
        target = y-b
        if schedule:
            contexts = model.encode(history, base)
            trace = model.rollout(contexts, model.zero_state(base), schedule)
            if fields is not None:
                for name, tensors in [('states',trace.states),('endpoints',trace.endpoints)]:
                    fields[name].append((torch.stack(tensors,2)*scale).cpu().numpy())
            forecasts = [model.interpolator.trajectory(contexts[0], e)*scale for e in trace.endpoints]
        elif model is not None:
            forecasts = [residual(model, history, base, None)*scale]
        else:
            forecasts = [torch.zeros_like(b)]
        for n, c in enumerate(forecasts):
            forecast = b+c
            error = forecast-y
            anchor = h[:, :, -1:]
            inc = torch.cat((anchor, forecast), 2).diff(dim=2) - torch.cat((anchor, y), 2).diff(dim=2)
            ky = torch.fft.fftfreq(c.size(-2), device=c.device)
            kx = torch.fft.fftfreq(c.size(-1), device=c.device)
            high = ky[:, None].square()+kx.square() >= 0.25**2
            def avg(v):
                return v.double().mean((1,3,4))
            metrics = dict(mse=avg(error.square()), energy=avg(c.square()), alignment=avg(2*c*target),
                           true_energy=avg(target.square()), increment_mse=avg(inc.square()),
                           hf_mse=avg(torch.fft.fft2(error, norm='ortho').abs().square()*high))
            if n:
                metrics['change_mse'] = avg((c-forecasts[n-1]).square())
            if schedule:
                state, endpoint = trace.states[n], trace.endpoints[n]
                diff = state-model.interpolator.at(contexts[0], endpoint, schedule[n])
                extra = {'d_rms': (diff*scale[:,:,0]).square().mean((1,2,3)).sqrt(),
                         'state_rms': (state*scale[:,:,0]).square().mean((1,2,3)).sqrt(),
                         'endpoint_rms': c[:,:,-1].square().mean((1,2,3)).sqrt()}
            else:
                extra = {}
            arrays = {k:v.tolist() for k,v in metrics.items()}
            scalars = {k:v.tolist() for k,v in extra.items()}
            for k, case in enumerate(cases[start:start+8]):
                for j in range(20):
                    row = dict(**tags, file=case['file'], re_group=case['group'], start=case['start'],
                               round=n+1, state_lead=schedule[n] if schedule else '', lead=j+1)
                    row.update({key:v[k][j] for key,v in arrays.items()})
                    row.setdefault('change_mse', '')
                    row.update({key:scalars[key][k] if key in scalars else ''
                                for key in ('d_rms','state_rms','endpoint_rms')})
                    rows.append(row)
    return rows


if __name__ == '__main__':
    setup()
    values, cases = cache('selection')
    rows = []
    for seed in SEEDS:
        for method in ('stage-B','DY-endpoint','DY-path-frozen-I','DY-path-joint'):
            model, mean, scale = source(seed, method)
            fields = dict(states=[],endpoints=[])
            rows += measure(values, cases, model, mean, scale, SCHEDULE, dict(method=method, seed=seed), fields)
            np.savez_compressed(OUT / f'validation-{seed}-{method}.npz',
                                **{k:np.concatenate(v) for k,v in fields.items()})
    write('prior_validation_rounds.csv', rows)
