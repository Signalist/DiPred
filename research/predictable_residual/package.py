"""Archive run receipts, tiny corrector checkpoints and plotted sample fields."""
import argparse
import csv
import gzip
import io
import json
import shutil
import tarfile
from pathlib import Path

from research.residual_20to20.data import digest
from research.structured_residual.core import SOURCE_PROTOCOL

LEDGER = Path('Corrector-no-gt/wake_audit/results/record_history.csv')


def blind_inventory(raw):
    protocol = json.loads(SOURCE_PROTOCOL.read_text())['records']
    assigned = {row['file'] for rows in protocol.values() for row in rows}
    with LEDGER.open() as f:
        original = {r['file']:r for r in csv.DictReader(f) if r['domain']=='original_NACA4418'}
    result = []
    for path in sorted(raw.glob('*.h5')):
        if path.name in assigned:
            continue
        info = original.get(path.name,{})
        result.append(dict(file=path.name, prior_roles=info.get('prior_roles'),
                           legacy_use=info.get('current_role'),
                           backbone_train=info.get('backbone_train'),
                           eligible_new_blind=False,
                           rationale=('Historical exposure ledger contains the record'
                                      if info else 'Independence could not be established')))
    return {'ledger_path':str(LEDGER),'ledger_sha256':digest(LEDGER),
            'registered_files':len(assigned),'available_files':len(list(raw.glob('*.h5'))),
            'outside_protocol':result}


def package(run, out, raw):
    selection = ('probes.json','selection_all.csv','probe_selection.csv','phase_oracle_selection.csv',
                 'gate_target_probes.csv','phase_case.npz')
    members = {str(p.relative_to(run)):p for p in (run/'models').iterdir()
               if p.suffix in ('.pt','.json')}
    members.update({key:run/key for key in selection})
    members['corpus/corpus.json'] = run/'corpus'/'corpus.json'
    members['freeze.json'] = run/'freeze.json'
    members['case.npz'] = out/'case.npz'
    archive = out/'study_artifacts.tar.gz'
    with archive.open('wb') as stream, gzip.GzipFile(filename='',mode='wb',fileobj=stream,mtime=0) as compressed:
        with tarfile.open(mode='w',fileobj=compressed) as tar:
            for name,path in sorted(members.items()):
                raw_bytes = path.read_bytes()
                entry = tarfile.TarInfo(name)
                entry.size = len(raw_bytes)
                tar.addfile(entry, io.BytesIO(raw_bytes))
    for key in selection:
        if key.endswith('.csv'):
            shutil.copyfile(run/key,out/key)
    inventory = blind_inventory(raw)
    (out/'blind_inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
    manifest = {'archive_sha256':digest(archive),'members':{key:digest(p) for key,p in sorted(members.items())}}
    (out/'study_artifacts.json').write_text(json.dumps(manifest,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('run','output','raw'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    package(args.run,args.output,args.raw)


if __name__=='__main__':
    main()
