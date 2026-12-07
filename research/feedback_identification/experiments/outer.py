"""One sealed batch per stage, using exactly the sources registered in the selection lock."""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from hashlib import sha256

HERE=Path(__file__).resolve().parent
study=Path('research/feedback_identification')
sys.path.insert(0,str(study/'eval_protocol'))
import evaluate
def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['confirm','final'])
    args=ap.parse_args()
    lock=json.loads((study/'experiments/frozen.json').read_text())
    paths={}
    for name,item in lock['arms'].items():
        source=study/'experiments/frozen'/item['file']
        if sha256(source.read_bytes()).hexdigest()!=item['code_sha']:
            raise RuntimeError('candidate code hash mismatch')
        check=study/'experiments/frozen'/name/'models.json'
        if sha256(check.read_bytes()).hexdigest()!=item['model_sha']:
            raise RuntimeError('checkpoint hash mismatch')
        spec=importlib.util.spec_from_file_location('adapter',source)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        evaluate.adapter=module
        record=evaluate.evaluate(args.stage,check.parent,item['mode'])
        paths[name]=record['path']
        assert record['model_sha']==item['model_sha']
    out=Path('.cache')/('outer-'+args.stage+'.json')
    out.write_text(json.dumps(paths,indent=2))
    print(args.stage,'completed',len(paths),'frozen arms',flush=True)
if __name__=='__main__':
    run()

