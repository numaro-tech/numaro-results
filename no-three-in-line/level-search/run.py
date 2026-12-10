"""Search separate residue levels in parallel, then check their additions together."""
import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('prime', type=int)
parser.add_argument('first_rank', type=int)
parser.add_argument('end_rank', type=int)
parser.add_argument('radius', type=int)
parser.add_argument('seed', type=Path)
parser.add_argument('workers', type=int, nargs='?', default=os.cpu_count() or 1)
parser.add_argument('--inner-radius', type=int, default=-1)
parser.add_argument('--search', default='/tmp/no3-explore-levels')
parser.add_argument('--screen', default='/tmp/no3-tangent-fastscreen')
parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent)
args = parser.parse_args()
seed = args.seed.resolve()
lines = seed.read_text().splitlines()
if int(lines[0].split()[0]) != args.prime:
    parser.error('the seed file uses a different prime')
if not 0 <= args.first_rank < args.end_rank or args.workers < 1:
    parser.error('ranks must form a nonempty interval, with at least one worker')
seed_points = set(lines[1:])
workers = min(args.workers, args.end_rank - args.first_rank)
tag = f'{args.prime}-{args.first_rank}-{args.end_rank}-{args.radius}'
args.output_dir.mkdir(exist_ok=True, parents=True)


def screen(menu, count, output):
    if count == 0:
        output.write_bytes(seed.read_bytes())
        return
    subprocess.run([args.screen, seed, str(count), '1', '1', '1829', output, menu],
                   stdout=subprocess.DEVNULL, check=True)


def search_shard(shard):
    menu = args.output_dir / f'{tag}.{shard}.menu'
    command = [args.search, seed, str(args.first_rank), str(args.end_rank),
               str(args.radius), str(shard), str(workers), '6500', '1829']
    if args.inner_radius >= 0:
        command.append(str(args.inner_radius))
    with menu.open('w') as stream:
        run = subprocess.run(command, stdout=stream, stderr=subprocess.PIPE,
                             text=True, check=True)
    with menu.open() as stream:
        count = sum(1 for _ in stream)
    output = menu.with_suffix('.edits')
    screen(menu, count, output)
    gained = set(output.read_text().splitlines()[1:]) - seed_points
    print(menu.name, run.stderr.strip(), 'accepted', len(gained), flush=True)
    return gained


with ThreadPoolExecutor(workers) as pool:
    futures = [pool.submit(search_shard, shard) for shard in range(workers)]
    candidates = set()
    for future in as_completed(futures):
        candidates.update(future.result())

combined = args.output_dir / f'{tag}.combined-menu'
combined.write_text(''.join(f'{point}\n' for point in sorted(candidates)))
result = args.output_dir / f'{tag}.result'
screen(combined, len(candidates), result)
print(result.name, result.read_text().splitlines()[0])
