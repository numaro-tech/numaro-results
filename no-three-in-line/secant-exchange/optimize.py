"""Reoptimize a pool of replacement sites, starting with a known feasible trade."""
import argparse
from pathlib import Path
from ortools.sat.python import cp_model

def coordinates(flat):
    return list(zip(flat[::2],flat[1::2]))
def board(path):
    lines=path.read_text().splitlines()
    prime,removed,added=map(int,lines[0].split())
    pts=[tuple(map(int,line.split())) for line in lines[1:]]
    assert len(pts)==removed+added
    return prime,set(pts[:removed]),set(pts[removed:])

cli=argparse.ArgumentParser(description=__doc__)
for name in ('start','incumbent','catalog','groups','output'):
    cli.add_argument(name,type=Path)
cli.add_argument('--seconds',type=int,default=60)
cli.add_argument('--workers',type=int,default=14)
cli.add_argument('--protect-published',type=Path)
args=cli.parse_args()
p,was_removed,was_added=board(args.start)
_,now_removed,now_added=board(args.incumbent)
gained=(now_added-was_added)|(was_removed-now_removed)
lost=(now_removed-was_removed)|(was_added-now_added)

m=cp_model.CpModel()
removed={}
pickup={}
sites=[]
def drop(q):
    if q not in removed:
        removed[q]=m.new_bool_var('')
    return removed[q]
for row in args.catalog.read_text().splitlines():
    point,*other=coordinates(list(map(int,row.split())))
    sites.append(point)
    v=pickup[point]=m.new_bool_var('')
    for a,b in zip(other[::2],other[1::2]):
        m.add(v<=drop(a)+drop(b))
for row in args.groups.read_text().splitlines():
    size,*rest=map(int,row.split()); olds=coordinates(rest[size:])
    m.add(sum(pickup[sites[i]] for i in rest[:size])-sum(drop(q) for q in olds)<=2-len(olds))
assert gained<=pickup.keys() and lost<=removed.keys()
for q,v in pickup.items():m.add_hint(v,int(q in gained))
for q,v in removed.items():m.add_hint(v,int(q in lost))
if args.protect_published:
    ref_prime,ref_missing,ref_added=board(args.protect_published)
    if ref_prime!=p or ref_missing or was_removed:
        raise ValueError('the preservation control requires the entire unedited original frame')
    for q,var in removed.items():
        if q not in was_added or q in ref_added:
            m.add(var==0)
gain=sum(pickup.values())-sum(removed.values())
m.add(gain>=len(gained)-len(lost))
m.maximize(gain)
s=cp_model.CpSolver()
s.parameters.max_time_in_seconds=args.seconds
s.parameters.num_search_workers=args.workers
class Save(cp_model.CpSolverSolutionCallback):
    def on_solution_callback(self):
        take={q for q,v in pickup.items() if self.value(v)}
        delete={q for q,v in removed.items() if self.value(v)}
        rem=(was_removed-take)|(delete-was_added)
        add=(was_added-delete)|(take-was_removed)
        assert not rem&add and len(add)-len(rem)==len(was_added)-len(was_removed)+len(take)-len(delete)
        rows=[f'{p} {len(rem)} {len(add)}']+[f'{x} {y}' for pts in (rem,add) for x,y in sorted(pts)]
        tmp=args.output.with_suffix('.partial')
        tmp.write_text('\n'.join(rows)+'\n');tmp.replace(args.output)
        print(f'net {len(take)-len(delete)}; take {len(take)}, release {len(delete)}',flush=True)
status=s.solve(m,Save())
print(s.status_name(status),s.objective_value,s.best_objective_bound)
