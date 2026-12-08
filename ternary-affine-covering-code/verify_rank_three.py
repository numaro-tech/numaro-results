"""Audit the flat classification and prove the rank-three optimum independently."""
import argparse
from itertools import product
import json
from pathlib import Path

from pysat.card import CardEnc, EncType
from verify import verify
from verify_tail_cases import refute


def representative(vector):
    inverse = next((digit for digit in vector if digit), 1)
    return tuple(inverse*digit % 3 for digit in vector)


def images():
    vectors = list(product(range(3), repeat=3))
    directions = sorted({representative(v) for v in vectors})
    maps = set()
    for a in vectors[1:]:
        for b in vectors[1:]:
            cross = tuple(a[(i+1)%3]*b[(i+2)%3] - a[(i+2)%3]*b[(i+1)%3] for i in range(3))
            if not any(x%3 for x in cross): continue
            for c in vectors[1:]:
                if sum(x*y for x,y in zip(c,cross))%3 == 0: continue
                basis = (a,b,c)
                maps.add(tuple(directions.index(representative(tuple(
                    sum(w[j]*v[j] for j in range(3)) % 3 for w in basis))) for v in directions))
    assert len(maps)==5616
    return directions, maps


def main(args):
    rows = list(map(json.loads,args.cases.read_text().splitlines()))
    dirs, maps = images()
    seen = set()
    for row in rows:
        cols = tuple(dirs.index(tuple(v)) for v in row['columns'])
        orbit = {tuple(sorted(m[i] for i in cols)) for m in maps}
        assert len(orbit)==row['orbit'] and not (seen & orbit)
        seen.update(orbit)
    # 77,520 multisets less one rank-zero, 13*7 rank-one and 13*301 rank-two.
    assert len(seen)==73515 and len(rows)==70
    points = list(product(range(3),repeat=7))
    witness = args.witness.read_text().split()
    verify(witness,7,3,14)
    in_flat = False
    for case, row in enumerate(rows):
        cols = row['columns']
        flat = sorted({tuple(sum(u*v for u,v in zip(coeff,c))%3 for c in cols)
                       for coeff in product(range(3),repeat=3)})
        assert len(flat)==27
        if set(witness) <= {''.join(map(str,w)) for w in flat}: in_flat = True
        incidences = {tuple(i for i,w in enumerate(flat,1) if sum(a!=b for a,b in zip(w,x))<=3): x for x in points}
        section = min(incidences,key=len)
        assert len(section)==row['min_ball_section']
        result = dict(case=case,orbit=row['orbit'],section_size=len(section))
        if len(section)<=2:
            result['coset_representative']=''.join(map(str,incidences[section]))
            assert 13*len(section)<27
        else:
            clauses = CardEnc.atmost(lits=list(range(1,28)),bound=13,encoding=EncType.seqcounter).clauses
            clauses += [list(c) for c in sorted(incidences)]
            result.update(refute(clauses,str(args.checker.resolve())))
        print(json.dumps(result),flush=True)
    assert len(witness)==14 and in_flat


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases',type=Path)
    parser.add_argument('witness',type=Path)
    parser.add_argument('checker',type=Path)
    main(parser.parse_args())
