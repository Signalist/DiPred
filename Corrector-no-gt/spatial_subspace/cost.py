"""Warm, synchronized inference for a complete 200-frame release on one initial history."""
import statistics
import time
import pandas as pd
import torch
from flow import Native
from .common import Background, OUT, batches, issue
from .rollout import make_policy


@torch.no_grad()
def run():
    native, bg = Native(), Background()
    _, initial = next(batches('development', [400], 200, size=1))
    names = ['native', 'analogsplit', 'analogdiagonal', 'A', 'C',
             'project_remaining_estimated', 'location_remaining_estimated', 'location_remaining_shrink']
    policies = {name: make_policy(name,42,bg) for name in names}
    samples = {name:[] for name in names}
    for rep in range(6):
        # Rotate execution order to distribute any slow trend across policies.
        for name in names[rep:]+names[:rep]:
            torch.cuda.synchronize()
            start = time.perf_counter()
            if name == 'native':
                history = initial
                for _ in range(10):
                    history = native(history)
            else:
                memory = bg.memory(initial)
                for _ in issue(native,bg,initial,memory,200,policies[name]):
                    pass
            torch.cuda.synchronize()
            if rep:
                samples[name].append((time.perf_counter()-start)*1000)
    rows = [dict(name=name, batch=1, frames=200, repetitions=len(times),
                 median_ms=statistics.median(times), min_ms=min(times), max_ms=max(times),
                 device=torch.cuda.get_device_name()) for name, times in samples.items()]
    pd.DataFrame(rows).to_csv(OUT/'inference_cost.csv',index=False)


if __name__=='__main__':
    run()
