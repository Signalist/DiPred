"""Check exact causal dependence and gradients of the parallel physical-frame update."""
import json
import torch

from .data import ROOT
from .full_residual_recurrence import ErrorRecurrence, scan


def check():
    torch.manual_seed(19)
    a, u = [torch.randn(2, 20, 3, 2, 3, device="cuda", dtype=torch.complex128)
            for _ in range(2)]
    a = (a / (1 + a.abs())).requires_grad_()
    u.requires_grad_()
    start = torch.randn_like(a[:, 0], requires_grad=True)
    state = start
    serial = []
    for j in range(20):
        state = a[:, j] * state + u[:, j]
        serial.append(state)
    direct = torch.stack(serial, 1)
    parallel = scan(a, u, start)
    max_error = float((direct - parallel).abs().max())
    grads = [torch.autograd.grad(v.abs().square().mean(), (a, u, start)) for v in (direct, parallel)]
    grad_error = max(float((x - y).abs().max()) for x, y in zip(*grads))
    assert max(max_error, grad_error) < 1e-11
    fields = torch.randn(20, 16, 4, 8, device="cuda")
    history = torch.randn_like(fields[:1])
    perturbed = fields.clone()
    perturbed[7] += 0.3
    ordered = ErrorRecurrence(16, True).cuda()
    single = ErrorRecurrence(16, False).cuda()
    single.load_state_dict(ordered.state_dict())
    out = dict(serial_max_error=max_error, serial_gradient_max_error=grad_error)
    for key, block in (("ordered", ordered), ("independent", single)):
        diff = (block(fields, history) - block(perturbed, history)).detach().abs()
        assert diff[:7].max() == 0 and diff[7].max() > 0
        assert bool(diff[8:].max() > 0) == (key == "ordered")
        out[key] = dict(before=float(diff[:7].max()), at=float(diff[7].max()),
                        after=float(diff[8:].max()))
    (ROOT / "results/full_residual_recurrence_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out, flush=True)


if __name__ == "__main__":
    check()
