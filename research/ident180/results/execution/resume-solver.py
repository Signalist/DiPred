from research.ident180.controller import *
label=sys.argv[1];task,queue=SCHEDULE[label];src=ROOT/'autoresearch-results';dest=RESULTS/'controller'/label
status=json.loads(invoke('status','--repo','.'));node=HERE/'candidates'/task/'node.json'
assert status['status']=='active'
done=[json.loads(l)['description'] for l in (src/'events.jsonl').read_text().splitlines() if json.loads(l)['event']=='iteration']
assert done==queue[:len(done)]
for n in queue[len(done):]:
    save(node,{'name':n})
    evt=json.loads(invoke('finish','--repo','.','--description',n));print(n,evt,flush=True)
    e=[json.loads(x) for x in (src/'events.jsonl').read_text().splitlines() if json.loads(x)['event']=='iteration'][-1]
    v=load(src/e['verify_log']);assert v['returncode']==0,v['stderr']
    if evt['status']!='active':break
dest.mkdir(exist_ok=True,parents=True)
for name,op in [('status.json',['status']),('history.tsv',['history','--format','tsv'])]:
    (dest/name).write_text(invoke(*op,'--repo','.'))
invoke('report','--repo','.')
for f in ('run.json','events.jsonl','report.html'):shutil.copyfile(src/f,dest/f)
shutil.copytree(src/'logs',dest/'logs')
invoke('archive','--repo','.')
subprocess.run(['git','add','--',str(dest.relative_to(ROOT))],check=True)
subprocess.run(['git','commit','-qm','Archive native '+label+' records'],check=True)
if load(node)['name']!=REF[task]:
    save(node,{'name':REF[task]});subprocess.run(['git','add','--',str(node)],check=True)
    subprocess.run(['git','commit','-qm','Restore fixed reference for the next family'],check=True)
