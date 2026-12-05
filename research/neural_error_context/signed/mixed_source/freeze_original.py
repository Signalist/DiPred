"""Lock the original-only half before simulation-source outcomes are read."""
import json
from lock import HERE,ARMS,load_tag
if __name__=='__main__':
    tags=[f'original_{a}_42_1500' for a in ARMS];models={t:load_tag(t)[1] for t in tags};out=dict(candidate=tags[0],models=models,allowed_panels=['confirm','reserve','foil','settings','paired']);p=HERE/'original_freeze.json'
    if p.exists() and json.loads(p.read_text())!=out:raise ValueError('changed original freeze')
    p.write_text(json.dumps(out,indent=2)+'\n')
