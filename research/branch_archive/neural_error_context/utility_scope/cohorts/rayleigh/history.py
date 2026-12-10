"""Match dataset-specific identifiers in readable research text. Distinguish mentions from use."""
import hashlib,json,re,subprocess
from pathlib import Path
from collections import Counter
from reserve_panel import ROOT as COHORTS
ROOT=COHORTS/'rayleigh'
from history_join import HOME
def run():
    terms=r'\brayleigh_benard\b|rayleigh_benard_Rayleigh_|TheWell[/\\]rayleigh_benard|the_well.*rayleigh.b[eé]nard|polymathic-ai[/\\]rayleigh_benard'
    roots=['TransPDE','DiPred+ResCrct','NHP-PDE','DPOT+VAE+Di','OLD']
    cmd=['rg','-i','-l','--no-messages','--no-ignore-vcs','--max-filesize','15M','-g','*.py','-g','*.ipynb','-g','*.json','-g','*.md','-g','*.csv','-g','*.yaml','-g','*.yml','-g','*.sh','-g','*.txt','-g','!**/.git/**','-g','!**/.cache/**','-g','!**/node_modules/**','-g','!**/utility_scope/**','-g','!**/site-packages/**','-g','!**/dist-packages/**',terms,*roots]
    done=subprocess.run(cmd,cwd=HOME,capture_output=True);rows=[]
    pattern=re.compile(terms,re.I)
    for path in done.stdout.decode().splitlines():
        p=HOME/path
        try:
            raw=p.read_bytes();lines=raw.decode(errors='ignore').splitlines();hits=[(j,line[:800]) for j,line in enumerate(lines,1) if pattern.search(line)]
        except OSError:continue
        rows.append(dict(path=path,sha256=hashlib.sha256(raw).hexdigest(),hits=len(hits),examples=hits[:4]))
    out=dict(command=cmd,returncode=done.returncode,scope_roots=roots,notes='Searches nonbinary research text <=15MB. Read errors/private or unindexed code, binary data/checkpoints, and undocumented runs may hide prior use. A hit is a pointer, not proof of evaluating a velocity file.',files=rows)
    (ROOT/'prior_search.json').write_text(json.dumps(out,indent=2)+'\n')
    print('results',len(rows),Counter(r['path'].split('/')[0] for r in rows));print('\n'.join(r['path'] for r in rows[:45]))
if __name__=='__main__':run()
