"""Pool sites where at least one endpoint of each blocker is shared by other offers."""
import argparse
from collections import Counter
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('passes',type=int)
p.add_argument('output',type=Path)
p.add_argument('shards',type=Path,nargs='+')
args=p.parse_args()
data={}
for shard in args.shards:
    for row in shard.read_text().splitlines():
        fields=list(map(int,row.split()))
        coords=list(zip(fields[::2],fields[1::2]))
        data[coords[0]]=tuple(zip(coords[1::2],coords[2::2]))
for _ in range(args.passes):
    frequency=Counter(point for blockers in data.values() for line in blockers for point in line)
    data={q:pairs for q,pairs in data.items() if all(any(frequency[p]>1 for p in line) for line in pairs)}
with args.output.open('w') as stream:
    for q,groups in sorted(data.items()):
        coords=[q]+[point for group in groups for point in group]
        print(*(v for point in coords for v in point),file=stream)
print('offered',len(data))
