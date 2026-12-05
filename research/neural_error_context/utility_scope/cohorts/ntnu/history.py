"""Search scientific workspace manifests, code and retained ledgers for these specific releases."""
from collections import Counter
import json,re,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
HOME=next(p for p in HERE.parents if (p/'TransPDE').is_dir() and (p/'DiPred+ResCrct').is_dir())
PATS={'mgn_exact':r'dm-meshgraphnets|meshgraphnets.{0,80}cylinder|cylinder.{0,80}meshgraphnets|cylinder_flow[/\\\\]test\.tfrecord|GeorgAUT/cylinder_flow_refined|OneScience-Group/cylinder_flow','mgn_broad':r'\bmeshgraphnets?\b|\bcylinder_flow\b|\bcylinderflow\b','ntnu_exact':r'10\.18710/ZZPUNJ|00_ReadMe_Exp3|3[AB]_e0(?:11|18)_(?:I|II|III|IV|V|VI)\.zip|Turbulence-induced anti-Stokes flow'}

def main():
    roots=['TransPDE','DiPred+ResCrct','NHP-PDE','DPOT+VAE+Di','OLD'];pat='|'.join(PATS.values());groups={k:re.compile(p,re.I) for k,p in PATS.items()}
    cmd=['rg','--files-with-matches','--ignore-case','--no-messages','--no-ignore-vcs','--max-filesize','15M']
    for glob in ('*.py','*.ipynb','*.json','*.md','*.csv','*.yaml','*.yml','*.sh','*.txt','!**/.git/**','!**/.cache/**','!**/node_modules/**','!**/utility_scope/**','!**/site-packages/**','!**/dist-packages/**'):cmd.extend(['-g',glob])
    done=subprocess.run(cmd+[pat]+roots,cwd=HOME,capture_output=True);out=[]
    for fname in sorted(done.stdout.decode().splitlines()):
        fp=HOME/fname
        try:lines=fp.read_text(errors='replace').splitlines()
        except (FileNotFoundError,PermissionError):continue
        found=[]
        for no,s in enumerate(lines,1):
            for key,pattern in groups.items():
                m=pattern.search(s)
                if m:found.append({'line':no,'match':m.group(0)[:150],'family':key})
        if found:out.append(dict(path=fname,matching_lines=len(found),examples=found[:8],families=sorted(set(f['family'] for f in found))))
    count=Counter(t for x in out for t in x['families']);res=dict(roots=roots,patterns=PATS,eligible='source and methodology text <=15MB; skips this campaign, hidden/system/vendor caches, weights and missing paths; prior undocumented training/foreign pretraining may remain',rg_exit=done.returncode,matching_file_counts=count,files=out)
    (HERE/'history.json').write_text(json.dumps(res,indent=2)+'\n');print(count,len(out))
if __name__=='__main__':main()
