"""Extract and check an independent set of one-for-one moves from exact line catalogues."""
import csv
import itertools
import random
import sys
from pathlib import Path
from collections import Counter
catalog,lines,out=map(Path,sys.argv[1:])
options=[list(map(int,l.split())) for l in catalog.read_text().splitlines()]
edges=[set() for _ in options]
for line in lines.read_text().splitlines():
    k,*data=map(int,line.split())
    for i,j in itertools.combinations(data[:k],2):
        edges[i].add(j);edges[j].add(i)
for row in options:assert len(row)==6
pairs=[(tuple(row[2:4]),tuple(row[4:])) for row in options]
degree=Counter(p for pair in pairs for p in pair)
best={}
for attempt in range(24):
    rng=random.Random(attempt)
    order=sorted(range(len(options)),key=lambda i:len(edges[i])+rng.random()*(1+attempt%4))
    used=set();moves={}
    for i in order:
        if edges[i].isdisjoint(moves):
            available=[p for p in pairs[i] if p not in used]
            if available:
                p=min(available,key=lambda q:degree[q])
                used.add(p);moves[i]=p
    if len(moves)>len(best):best=moves
assert len(set(best.values()))==len(best)
for i,p in best.items():assert p in pairs[i] and edges[i].isdisjoint(best)
with out.open('w') as stream:
    writer=csv.writer(stream)
    writer.writerow(['old_x','old_y','new_x','new_y'])
    for i,p in sorted(best.items()):writer.writerow([*p,*options[i][:2]])
print(len(best))
