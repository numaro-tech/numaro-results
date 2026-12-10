"""Rebuild the three-stage blocker catalogue for a set of candidate files."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import subprocess
cli=argparse.ArgumentParser(description=__doc__)
cli.add_argument('seed',type=Path)
cli.add_argument('out',type=Path)
cli.add_argument('menus',nargs='+',type=Path)
cli.add_argument('--bin-dir',type=Path,default=Path('/tmp'))
cli.add_argument('--workers',type=int,default=14)
args=cli.parse_args()
args.out.mkdir(parents=True,exist_ok=True)
points=set()
for menu in args.menus:
    with menu.open() as f:points.update(line.strip() for line in f)
points.difference_update(args.seed.read_text().splitlines()[1:])
all_sites=args.out/'sites.txt'
with all_sites.open('w') as stream:
    for row in sorted(points):print(row,file=stream)
print('distinct unoccupied offers',len(points),flush=True)
def shard(i):
    short=args.out/f'short-{i}.txt'
    pairs=args.out/f'pairs-{i}.txt'
    cat=args.out/f'cat-{i}.txt'
    with short.open('w') as dst:
        subprocess.run([args.bin_dir/'no3-sec-sieve',args.seed,all_sites,'14',str(i),str(args.workers),'2'],stdout=dst,check=True)
    with short.open() as src,pairs.open('w') as dst:
        subprocess.run([args.bin_dir/'no3-sec-pairs'],stdin=src,stdout=dst,check=True)
    with pairs.open() as src,cat.open('w') as dst:
        subprocess.run([args.bin_dir/'no3-sec-cat',args.seed],stdin=src,stdout=dst,check=True)
with ThreadPoolExecutor(args.workers) as pool:list(pool.map(shard,range(args.workers)))
