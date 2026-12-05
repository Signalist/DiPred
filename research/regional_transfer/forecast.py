"""Projection of one frozen forecast. No future or condition identifier enters issue()."""

import torch
from context_net import saved, ContextNet, predict
from law import ROOT as PRIOR
from data import OUT
from fit import center
from queries import field_factors, deviations, direct_deviations, averages


class Forecast:
    def __init__(self):
        ck = torch.load(OUT / "heads.pt", map_location="cuda")
        self.net = ContextNet("Lwide").cuda().eval()
        self.net.load_state_dict(ck["risk"])
        self.coef = ck["coef"]
        self.old_net = saved("risk", "Lwide", 42)
        self.old = torch.load(OUT / "legacy.pt", map_location="cuda")
        self.p = {
            (m, src): torch.load(OUT / f"{m}-{src}.pt", map_location="cuda")
            for m in ("base", "adjusted")
            for src in ("inside", "held")
        }

    def issue(self, z, v, lock=None):
        mu = averages(v.double())
        off = center(z, self.coef)
        adj = averages((v + off).double())
        original = predict(self.old_net, z, "risk").clamp_min(0.0002) * self.old["cal"]
        raw = predict(self.net, z, "risk").clamp_min(0.0002)
        out = {}

        def put(name, m, sig):
            out[name] = (m, sig)

        def families(tag, m, s, p):
            put(tag + "independent", m, deviations(s))
            for k in ("separable", "joint"):
                put(tag + k, m, deviations(s, *field_factors(p, k), 0.05))
            for k in ("shared", "task", "six", "loo"):
                put(tag + k, m, direct_deviations(s, p, k))

        for k in ("separable", "joint"):
            put(
                "original_" + k,
                mu,
                deviations(original, *field_factors(self.old, k, True)),
            )
        families("legacy_", mu, original, self.old)
        base = self.p["base", "inside"]
        s = raw * base["cal"]
        factors = field_factors(base, "separable")
        sep = deviations(s, *factors, 0.05)
        put("M0_sep", mu, sep)
        put("M0_ind", mu, deviations(s))
        # Translation only, for attribution at fixed forecast width; no covariance interpretation.
        put("M1_translation", adj, sep)
        put("M1_ind", adj, deviations(s))
        pa = self.p["adjusted", "inside"]
        put("M1_refit", adj, deviations(s, *field_factors(pa, "separable"), 0.05))
        for name, m in [("base", mu), ("adjusted", adj)]:
            pi = self.p[name, "inside"]
            ph = self.p[name, "held"]
            for src, p in [("inside", pi), ("held", ph)]:
                sig = raw * p["cal"]
                put(
                    name + "_scale_" + src,
                    m,
                    deviations(sig, *field_factors(pi, "separable"), 0.05),
                )
                put(
                    name + "_corr_" + src,
                    m,
                    deviations(raw * pi["cal"], *field_factors(p, "separable"), 0.05),
                )
                put(
                    name + "_both_" + src,
                    m,
                    deviations(sig, *field_factors(p, "separable"), 0.05),
                )
        if lock:
            name = lock["center"]
            src = lock["scale"]
            p = self.p[name, "held"]
            s = raw * self.p[name, src]["cal"]
            mu3 = mu if name == "base" else adj
            families("M3_", mu3, s, p)
            # Use direct offsets calibrated with the exact selected pointwise scale.
            alt = lock.get("direct")
            if alt:
                p = dict(
                    p,
                    direct=torch.tensor(
                        alt["factor"], device=s.device, dtype=torch.float64
                    ),
                    direct_corr=torch.tensor(
                        alt["corr"], device=s.device, dtype=torch.float64
                    ),
                )
                for k in ("shared", "task", "six", "loo"):
                    put("M3_" + k, mu3, direct_deviations(s, p, k))
        return out, off
