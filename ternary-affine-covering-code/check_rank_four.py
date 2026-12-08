"""Check coverings in orthogonal complements of the classified rank-three spaces."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from pysat.card import CardEnc, EncType
from pysat.solvers import Cadical195
from verify import verify
from verify_tail_cases import refute


def main(args):
    points=np.array(list(product(range(3),repeat=7)),dtype=int)
    for i, line in enumerate(args.cases.read_text().splitlines()):
        cols=np.array(json.loads(line)['columns'])
        flat=points[np.all(points @ cols % 3 == 0,axis=1)]
        assert len(flat)==81
        hits=np.count_nonzero(points[:,None]!=flat,axis=-1)<=3
        smallest=int(hits.sum(axis=1).min())
        row=dict(case=i,budget=args.budget,min_ball_section=smallest)
        if args.budget*smallest<81:
            row['status']='counting exclusion'
        else:
            distinct=np.unique(hits,axis=0)
            clauses=[list(map(int,np.flatnonzero(scope)+1)) for scope in distinct]
            clauses += CardEnc.atmost(lits=list(range(1,82)),bound=args.budget,encoding=EncType.seqcounter).clauses
            # Translation by any selected center preserves the ambient flat.
            clauses.append([1])
            with Cadical195(bootstrap_with=clauses) as solver:
                solver.conf_budget(args.conflicts)
                decision=solver.solve_limited()
                if decision is True:
                    selected={v for v in solver.get_model() if 1<=v<=81}
                    words=[''.join(map(str,flat[v-1])) for v in sorted(selected)]
                    verify(words,7,3,args.budget)
                    row.update(status='cover',witness=words)
                elif decision is False:
                    row.update(refute(clauses,str(args.checker.resolve()),args.conflicts))
                else: row['status']='undecided'
        print(json.dumps(row),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases',type=Path)
    parser.add_argument('checker',type=Path)
    parser.add_argument('--budget',type=int,default=11)
    parser.add_argument('--conflicts',type=int,default=15000)
    main(parser.parse_args())
