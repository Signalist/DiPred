"""Release only completed selected checkpoints, without waiting for supplementary arms."""
import argparse,json
from io_mixed import HERE
from lock import load_tag
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out');p.add_argument('tags',nargs='+');a=p.parse_args()
    models={t:load_tag(t)[1] for t in a.tags};d=dict(candidate=a.tags[0],models=models,allowed_panels=['confirm','reserve','foil','settings','paired'],status='source-frozen priority comparison');path=HERE/a.out
    if path.exists() and d!=json.loads(path.read_text()):raise ValueError('previously released weight list changed')
    path.write_text(json.dumps(d,indent=2)+'\n')
