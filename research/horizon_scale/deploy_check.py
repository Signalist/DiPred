"""Exercise public issuance, snapshot reset, endpoint anchoring and schedule clocks."""
import numpy as np
import torch
from .data import OUT, DEVICE, CFG, files, CACHE, read_json, save_json, setup
from .predict import Session, forecast
from .model import patches
from .evaluate import restore, basepath
from research.structured_residual.core import Native


def run():
    record = files('selection')[0]
    x, paths = torch.load(CACHE / (record['file'] + '.pt'), map_location=DEVICE)
    h = x[:1]
    native = Native(device=DEVICE)
    checks = []
    for l in CFG['lengths']:
        b = paths[0][:l//20].unsqueeze(0)
        truth = x[1:1+l//20].transpose(0,1).reshape(1,2,l,32,64)
        net = restore(basepath(l, 'direct')/'42')
        for closed in (False, True):
            calls = native.calls
            z = forecast(h, l, net, native, closed)
            assert z.shape == truth.shape and torch.isfinite(z).all() and native.calls-calls == l//20
            checks.append(dict(L=l, route='closed' if closed else 'open', native_calls=native.calls-calls,
                               first_u=float(z[0,0,0,0,0]), mse=float((z-truth).double().square().mean())))
        if l not in read_json(OUT/'selection.json')['C']:
            continue
        for arm in ('single1','dy1'):
            s = Session(l, arm)
            model = s.stream.net
            state, endpoint, times = [], [], []
            handles = [model.state.register_forward_pre_hook(lambda mod, inp: state.append(inp[0].detach())),
                       model.time.register_forward_pre_hook(lambda mod, inp: times.append(inp[0].detach().cpu().tolist())),
                       model.end.register_forward_hook(lambda mod, inp, out: endpoint.append(out.detach()))]
            expected = [0] if arm == 'single1' else [i*l//4 for i in range(4)]
            with torch.no_grad():
                d = model(h,b,b,b*.01,h.new_ones(1))
            for handle in handles:
                handle.remove()
            assert all(torch.count_nonzero(t)==0 for t in state[:1]) and len(endpoint)==len(expected)
            np.testing.assert_allclose(times, [[j/l,.02*j] for j in expected], atol=1e-6)
            last = patches(d[:,-1:,:,-1:])[:,0]
            assert torch.equal(last, .02*endpoint[-1])
            s.reset(h)
            first = s.predict()
            s.reveal(truth)
            assert s.stream.steps==1 and torch.equal(s.h,truth[:,:,-20:])
            second = s.predict()
            s.reset(h)
            assert torch.equal(first,s.predict()) and torch.isfinite(second).all()
            checks.append(dict(L=l,arm=arm,times=times,zero_boundary=True,endpoint_exact=True,
                               full_session_reset_equal=True, second_issue_finite=True))
    save_json(OUT/'deployment.json',dict(file=record['file'], checks=checks))


if __name__ == '__main__':
    setup()
    run()
