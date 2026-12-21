"""Run python3 verify_matrix.py next to the six example CSV files."""
from itertools import product, combinations
from pathlib import Path
import csv

models = {
    'hardware': ('33223', ['13***', '**21*']),
    'browser': ('343222', ['14****', '24****', '**312*']),
    'agent': ('3332222', ['12*****', '*3**2**']),
}

def permitted(row, exclusions):
    return not any(all(c == '*' or int(c) == x for c,x in zip(pattern,row))
                   for pattern in exclusions)

def interactions(rows, strength):
    return {c for row in rows for c in combinations(enumerate(row), strength)}

for name, (sizes, exclusions) in models.items():
    full = product(*(range(1,int(s)+1) for s in sizes))
    valid = {row for row in full if permitted(row, exclusions)}
    for t in (2,3):
        path = Path(__file__).with_name(f'{name}-{t}.csv')
        with path.open(newline='') as f:
            rows = [tuple(map(int, row)) for row in csv.reader(f)]
        required = interactions(valid, t)
        if not set(rows) <= valid or len(rows) != len(set(rows)) or interactions(rows, t) != required:
            raise ValueError(path.name)
        print(path.name, len(rows), 'of', len(valid), 'runs cover all', len(required), 'interactions')
