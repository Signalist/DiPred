"""Bind evaluation to source, weights and intervention specifications."""
from .common import HERE,OUT,parent


def inputs():
    files=[HERE/s for s in ('common.py','train.py','panels.py','score.py','protocol.json','interventions.json')]
    files.extend(OUT/s for s in ('registration.json','freeze.json'))
    return {str(p.relative_to(HERE)):parent.digest(p) for p in files}


def check():
    assert parent.read_json(OUT/'assessment-lock.json')==inputs()


if __name__=='__main__':parent.save_json(OUT/'assessment-lock.json',inputs())
