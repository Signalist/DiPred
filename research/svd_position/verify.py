"""Read published cases without model weights and verify the numerical release."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

P=json.loads(Path(__file__).with_name('protocol.json').read_text())


def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda:stream.read(1<<20),b''):
            value.update(part)
    return value.hexdigest()


def read_case(root, trajectory, method):
    """Return original physical arrays and their model/location metadata."""
    packet=json.loads((root/'statistics/field_manifest.json').read_text())
    window,=[w for w in packet['windows'] if w['trajectory']==trajectory]
    model,=[m for m in window['models'] if m['method']==method]
    stats=root/'statistics'
    fields={}
    keys=dict.fromkeys(window[key] for key in ('grid','shared','shared_svd'))
    if method!='Native':
        keys.update(dict.fromkeys(model[key] for key in ('field','svd')))
    for name in keys:
        with np.load(stats/name,allow_pickle=False) as item:
            fields.update({key:item[key] for key in item.files})
    fields['error_before']=fields['residual_gt']
    if method=='Native':
        fields.update(pred=fields['backbone_pred'],error_after=fields['residual_gt'],
                      corrector=np.zeros_like(fields['backbone_pred']))
    return fields,window,model


def index(root):
    field=json.loads((root/'statistics/field_manifest.json').read_text())
    npz={r['path']:r for r in field['npz']}
    entries=[]
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.name=='manifest.json':
            continue
        rel=path.relative_to(root).as_posix()
        if path.stat().st_size>=100*(1<<20) or path.suffix in ('.pt','.pth','.ckpt','.safetensors'):
            raise ValueError(f'Unsupported file for publication: {rel}')
        entry={'path':rel,'sha256':digest(path),'bytes':path.stat().st_size}
        if path.suffix=='.npz':
            record=npz[path.relative_to(root/'statistics').as_posix()]
            if entry['sha256']!=record['sha256']:
                raise ValueError(f'Changed exported arrays: {rel}')
            entry={**record,**entry}
        elif rel.endswith(('.csv','.csv.gz')):
            stream=gzip.open if rel.endswith('.gz') else open
            with stream(path,'rt',encoding='utf-8',newline='') as handle:
                reader=csv.reader(handle)
                entry.update(columns=next(reader),rows=sum(1 for _ in reader))
        entries.append(entry)
    (root/'manifest.json').write_text(json.dumps({'schema':1,'git_lfs':False,'files':entries},indent=2)+'\n')


def verify(root, source=None, arrow=None):
    all_files=json.loads((root/'manifest.json').read_text())['files']
    for row in all_files:
        path=root/row['path']
        if not path.is_file() or digest(path)!=row['sha256'] or path.stat().st_size!=row['bytes']:
            raise ValueError(f'Invalid artifact: {path}')
        if path.suffix=='.npz':
            with np.load(path,allow_pickle=False) as z:
                if set(z.files)!=set(row['arrays']):
                    raise ValueError(f'Unexpected stored arrays: {path}')
                for key,meta in row['arrays'].items():
                    if list(z[key].shape)!=meta['shape'] or str(z[key].dtype)!=meta['dtype']:
                        raise ValueError(f'Shape or dtype differs: {path}/{key}')
        if path.stat().st_size<1024 and path.read_bytes().startswith(b'version https://git-lfs.github.com'):
            raise ValueError(f'Git LFS pointer: {path}')
    stats=root/'statistics'
    packet=json.loads((stats/'field_manifest.json').read_text())
    frozen=json.loads((stats/'freeze.json').read_text())
    protocols=json.loads((stats/'run.json').read_text())
    for filename,identity in protocols['sources'].items():
        assert digest(Path(__file__).with_name(filename))==identity
    def records(path):
        with path.open() as stream:
            return list(csv.DictReader(stream))
    rows=records(stats/'registry.csv')
    fitting=[r for r in rows if r['phase']=='full']
    assert len(fitting)==frozen['expected_formal']
    assert {r['id'] for r in fitting if r['status']=='ok'}==set(frozen['trained'])
    receipts=json.loads((stats/'receipts.json').read_text())
    groups={}
    for row in rows:
        groups.setdefault(row['trace_file'],[]).append(row)
    for file, expected in groups.items():
        with gzip.open(stats/file,'rt') as handle:
            steps={}
            for row in csv.DictReader(handle):
                steps.setdefault(row['id'],[]).append(int(row['step']))
        assert set(steps)=={r['id'] for r in expected}
        for row in expected:
            assert steps[row['id']]==list(range(1,int(row['steps'])+1))
    for key,rec in frozen['trained'].items():
        meta=receipts[key]
        assert meta['steps_written']==P['full_steps']
        assert meta['weights_sha256']==rec['weights_sha256']
        assert meta['run_sha256']==digest(stats/'run.json')
    fit=json.loads((stats/'fit_cases.json').read_text())
    selection=json.loads((stats/'selection_cases.json').read_text())
    test=json.loads((stats/'coverage.json').read_text())['records']
    spl=[{row['file'] for row in records} for records in (fit,selection,test)]
    assert set.union(*spl) and len(set.union(*spl))==sum(map(len,spl))
    assert len(fit)==123 and len(selection)==10
    assert protocols['codec_sha256']
    expected_test_pairs={(r['method'],r['seed']) for r in frozen['trained'].values()}
    expected_test_pairs.update((k,s) for k in ('SimpleRes','SimpleRes-cal') for s in P['seeds'])
    expected_test_pairs.add(('Native',0))
    seen=set()
    with gzip.open(stats/'test_by_track_lead_channel.csv.gz','rt') as stream:
        for row in csv.DictReader(stream):
            assert int(row['origins'])==829
            seen.add((row['method'],int(row['seed']),row['file'],int(row['lead']),row['channel']))
    assert len(seen)==len(expected_test_pairs)*12*20*2
    assert {(r[0],r[1]) for r in seen}==expected_test_pairs
    window_count=sum(len(x['models']) for x in packet['windows'])
    for window in packet['windows']:
        for position in range(1,6):
            requested=f'best_full_validation_P{position}'
            best=[entry for entry in window['models'] if requested in entry['selection']]
            assert len(best)==1 and best[0]['method'].startswith(f'P{position}-')
            assert '-time.' not in best[0]['method']
        for entry in window['models']:
            field,written,model=read_case(root,window['trajectory'],entry['method'])
            assert written['origin']==window['origin']
            np.testing.assert_array_equal(field['pred'],field['backbone_pred']+field['corrector'])
            np.testing.assert_array_equal(field['residual_gt'],field['gt']-field['backbone_pred'])
            np.testing.assert_array_equal(field['error_after'],field['gt']-field['pred'])
            error=np.mean(field['error_after']**2,axis=(-2,-1))
            np.testing.assert_allclose(error,model['mse'],atol=2e-8,rtol=2e-5)
            for target in ('gt','history'):
                full=field[target+'_source']
                if window.get('source_kind')=='arrow':
                    pooled=full.reshape(2,20,32,2,64,2).mean((3,5))
                    np.testing.assert_allclose(pooled,field[target],atol=2e-8,rtol=2e-6)
                else:
                    np.testing.assert_array_equal(full[:,:,::2,::2],field[target])
            if 'latent_shallow' in field:
                assert field['latent_shallow'].shape==(20,32,8,16)
                assert field['latent_deep'].shape==(20,32,8,16)
            if source and window.get('source_kind')!='arrow':
                import h5py
                with h5py.File(source/window['trajectory'],'r') as h5:
                    for name in ('history','target'):
                        i=window[f'{name}_frame_index']
                        values=np.stack([h5[key][i[0]:i[-1]+1] for key in ('u','v')]).astype(np.float32)
                        k='history_source' if name=='history' else 'gt_source'
                        np.testing.assert_array_equal(values,field[k])
        if arrow and window.get('source_kind')=='arrow':
            from .export_cylinder import source_slice
            case={'batch':window['source_batch'],'row':window['source_row'],'file':window['trajectory'],
                  'shape':window['source_shape']}
            part=arrow/window['arrow_file']
            assert digest(part)==window['arrow_sha256']
            actual,grids,time=source_slice(part,case,window['origin'])
            np.testing.assert_array_equal(actual[:,:20],field['history_source'])
            np.testing.assert_array_equal(actual[:,20:],field['gt_source'])
            for key in ('x','y'):
                np.testing.assert_array_equal(grids[key],field[key+'_source'])
            np.testing.assert_array_equal(time[:20],field['history_time'])
            np.testing.assert_array_equal(time[20:],field['target_time'])
    print(f'{len(all_files)} files; {len(rows)} training episodes; {len(seen)} historical summaries; {window_count} physical method-windows verified')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('index','verify'))
    p.add_argument('report',type=Path)
    p.add_argument('--source',type=Path)
    p.add_argument('--arrow',type=Path)
    a=p.parse_args()
    if a.mode=='index':
        index(a.report)
    else:
        verify(a.report,a.source,a.arrow)


if __name__=='__main__':
    main()
