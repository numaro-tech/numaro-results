"""Run python3 verify.py after extracting the archive. Checks direct designs and propagates bounds."""
from itertools import combinations
from pathlib import Path
from math import comb
import json

root = Path(__file__).resolve().parent
data = json.loads((root / 'results.json').read_text())
total = 0
cells = set()
for row in data['direct_records']:
    v, k, t, n = (row[key] for key in ('v', 'k', 't', 'ours'))
    name = f'C_{v}_{k}_{t}_{n}.txt'
    blocks = [tuple(map(int, line.split())) for line in (root / name).read_text().splitlines()]
    if (v,k,t) in cells or len(blocks) != n or len(set(blocks)) != n:
        raise ValueError(name)
    cells.add((v,k,t))
    missing = set(combinations(range(1, v+1), t))
    for block in blocks:
        if len(block) != k or tuple(sorted(set(block))) != block or min(block)<1 or max(block)>v:
            raise ValueError((name, block))
        missing.difference_update(combinations(block, t))
    if missing:
        raise ValueError((name, len(missing), next(iter(missing))))
    total += comb(v, t)
    print(name, 'PASS')
if len(cells) != 51 or total != 2357439:
    raise ValueError('Incomplete release')
print(len(cells), 'designs,', total, 'subsets, 0 uncovered')

# Compare both tables after identical fixed-point propagation.
def close(table):
    a = table.copy()
    while True:
        before = a.copy()
        for (v,k,t), bound in a.items():
            parent = a.get((v+1,k+1,t+1))
            a[v,k,t] = min(bound, a.get((v+1,k,t), bound), a.get((v,k-1,t), bound),
                           (k+1)*parent//(v+1) if parent else bound,
                           a.get((v-1,k,t), bound)+a.get((v-1,k-1,t-1), bound))
        if before == a:
            return a

table = {tuple(map(int,key.split(','))): n for key,n in json.loads((root/'baseline.json').read_text()).items()}
base = close(table)
expected = {}
for r in data['direct_records'] + data['derived_records']:
    key = r['v'], r['k'], r['t']
    if table[key] != r['dec2026_prev'] or base[key] <= r['ours']:
        raise ValueError(key)
    expected[key] = r['ours']
    if key in cells:
        table[key] = r['ours']
after = close(table)
if {key:n for key,n in after.items() if n < base[key]} != expected:
    raise ValueError('Derived results disagree')
print(len(expected), 'improvements,', sum(base[k]-after[k] for k in expected), 'blocks saved after closure')
