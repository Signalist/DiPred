"""Lock an issue-only panel by metadata without opening either field or outcome."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DY = Path(os.environ.get('DIPRED_DY_RESEARCH', ROOT.parents[3] / 'DiPred-DY/research'))
DOMAINS = ['cylinder', 'controlled_cylinder']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(node):
    if isinstance(node, list):
        for item in node:
            yield from records(item)
    if isinstance(node, dict):
        if 'file' in node and ('group' in node or 'domain' in node):
            yield node.get('group', node.get('domain')), node['file']
        for item in node.values():
            yield from records(item)


def register():
    parent = DY / 'window_transfer/results/panels.json'
    inventory = json.loads(parent.read_text())
    exclusion = {
        'feedback_components/results/registry.json': ['pairs', 'library'],
        'identified_state/results/registry.json': ['new', 'pairs'],
        'output_calibration/results/register.json': ['selected'],
        'window_transfer/results/panels.json': ['selected', 'previously_catalogued_transfer'],
    }
    blocked = set()
    for path, keys in exclusion.items():
        values = json.loads((DY / path).read_text())
        for key in keys:
            blocked.update(records(values[key]))
    chosen = []
    pools = {}
    for domain in DOMAINS:
        pool = [r for r in inventory['inventory'] if r['domain'] == domain
                and (domain, r['file']) not in blocked and r['frames'] >= 440]
        pool.sort(key=lambda r: hashlib.sha256(('campaign-aa1/' + domain + '/' + r['file']).encode()).digest())
        pools[domain] = len(pool)
        chosen.extend(pool[:12])
    assert all(n >= 6 for n in pools.values()), pools
    out = dict(parent='1db2baf9cbb73a8ef2a44f10b22ae677fec56bf3',
               rule='First 12 per domain by SHA256(campaign-aa1/domain/file); use all if fewer. Min 440 synchronized frames.',
               scope='New to this campaign; these names were catalogued. Exclusions cover specified older DY experiments only. No global blindness claim.',
               origins=[0, 400], exclusion={p:dict(keys=k,sha256=digest(DY/p)) for p,k in exclusion.items()},
               pools=pools, selected=chosen)
    target = ROOT/'panel.json'
    content = json.dumps(out, indent=2) + '\n'
    if target.exists() and target.read_text() != content:
        raise ValueError('Locked panel changed')
    target.write_text(content)
    print(pools, len(chosen), digest(target))


if __name__ == '__main__':
    register()
