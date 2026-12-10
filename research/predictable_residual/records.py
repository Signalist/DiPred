"""Store complete score tables as independent, readable trajectory shards."""
import argparse
import gzip
from pathlib import Path

import pandas as pd

TABLES = ('attribution', 'autonomous_180')


def read_stats(directory, name, **kwargs):
    shards = sorted((directory/name).glob('*.csv.gz'))
    if shards:
        return pd.concat((pd.read_csv(shard,**kwargs) for shard in shards),ignore_index=True)
    return pd.read_csv(directory/f'{name}.csv.gz',**kwargs)


def shard_scores(directory, name):
    source = directory/f'{name}.csv.gz'
    output = directory/name
    output.mkdir(parents=True,exist_ok=True)
    with gzip.open(source,'rt') as stream:
        header = stream.readline().encode()
        fields = header.decode().strip().split(',')
        # The fixed group/lead keys cluster repeated Native scores across arms.
        order = ['dimension','group','channel','lead','arm','seed'] if name=='attribution' else [
            'start','lead','channel','arm','seed']
        columns = [fields.index(value) for value in order]
        tracks = {}
        for line in stream:
            file = line.split(',',1)[0]
            tracks.setdefault(file,[]).append(line)
    for file, lines in tracks.items():
        ordered = sorted(lines,key=lambda line:tuple(line.split(',')[i] for i in columns))
        path = output/Path(file).with_suffix('.csv.gz')
        with path.open('wb') as handle, gzip.GzipFile(filename='',fileobj=handle,mode='wb',mtime=0) as compressed:
            compressed.write(header)
            compressed.write(''.join(ordered).encode())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('statistics',type=Path)
    parser.add_argument('name',choices=TABLES)
    args=parser.parse_args()
    shard_scores(args.statistics,args.name)


if __name__=='__main__':
    main()
