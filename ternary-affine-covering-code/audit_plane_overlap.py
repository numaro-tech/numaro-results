"""Audit all six-point cases, the checker receipts, and positive completion controls."""
import argparse
from itertools import combinations, product
import json
from pathlib import Path
import subprocess

from verify import decode, hamming, verify


def main(args):
    with args.duals.open() as f:
        rows=list(map(json.loads,f))
    results=[list(map(int,l.split())) for l in args.receipts.read_text().splitlines()]
    assert len(rows)==len(results)==360
    families={}
    for i,(r,result) in enumerate(zip(rows,results)):
        assert result[:3]==[i,r['mass'],r['cap']] and result[4:]==[0]
        counts=tuple(r['directions'])
        canonical=((0,0),)*(7-sum(counts))+sum(((col,)*n for col,n in zip(((1,0),(0,1),(1,1),(1,2)),counts)),())
        plane=[''.join(str((a*u+b*v)%3) for u,v in canonical) for a,b in product(range(3),repeat=2)]
        fixed=tuple(r['centers'])
        assert len(set(fixed))==6 and set(fixed)<=set(plane)
        translations=families.setdefault(counts,set())
        for shift in plane:
            translated=frozenset(''.join(str((int(a)+int(b))%3) for a,b in zip(w,shift)) for w in fixed)
            translations.add(translated)
        assert all(w in plane for w in fixed)
    expected={counts for counts in product(range(8),repeat=4) if sum(counts)<=7 and counts[1]>0 and tuple(sorted(counts,reverse=True))==counts}
    assert families.keys()==expected and all(len(group)==84 for group in families.values())
    seed=args.seed.read_text().split()
    verify(seed,7,3,12)
    points=list(map(''.join,product('012',repeat=7)))
    controls=[]
    for keep in (7,8,10):
        fixed=seed[:keep]
        weights=[int(all(hamming(x,c)>3 for c in fixed)) for x in points]
        line=' '.join(map(str,[0,keep,*[int(c,3) for c in fixed],*weights]))
        run=subprocess.run([args.checker,'12'],input=line+'\n',text=True,check=True,capture_output=True)
        _,_,_,_,n,*chosen=map(int,run.stdout.split())
        assert len(chosen)==n and n>0
        cover=fixed+[decode(c,7) for c in chosen]
        verify(cover,7,3,12)
        controls.append(dict(fixed=keep,found=len(cover)))
    print(json.dumps(dict(types=len(families), subsets_per_plane=84,cases=len(results),
                          counting_only=sum(r['excluded'] for r in rows),
                          recursive_nodes=sum(r[3] for r in results),positive_controls=controls)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('duals','receipts','seed','checker'): p.add_argument(name,type=Path)
    main(p.parse_args())
