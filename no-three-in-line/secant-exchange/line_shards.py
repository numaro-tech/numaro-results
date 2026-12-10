"""Enumerate the cross-candidate line constraints, assigning each line to one shard."""
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copyfileobj
cli=argparse.ArgumentParser(description=__doc__)
cli.add_argument('side',type=int)
for name in ('board','catalog','output','binary'):
    cli.add_argument(name,type=Path)
cli.add_argument('--workers',type=int,default=14)
args=cli.parse_args()
with TemporaryDirectory() as work:
    def one(i):
        dest=Path(work)/str(i)
        with dest.open('w') as stream:
            subprocess.run([args.binary,str(args.side),args.board,args.catalog,str(i),str(args.workers)],stdout=stream,check=True)
        return dest
    with ThreadPoolExecutor(args.workers) as pool, args.output.open('wb') as out:
        for path in pool.map(one,range(args.workers)):
            with path.open('rb') as src:copyfileobj(src,out)
