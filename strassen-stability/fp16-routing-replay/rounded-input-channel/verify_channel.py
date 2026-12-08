"""Independent exhaustive rounding checks, finite-fiber checks and lossless side-packet replays."""
from fractions import Fraction as F
from itertools import combinations,product
from pathlib import Path
import json
import sys
import numpy as np
from channel import GRID, bounds, exact_dot_range, decode_entry, forms, hidden_ranges, rn, round_dot, side_packet, restore

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'orbit-frontier'))
from verify import TERMS,transform,verify_tensor


def direction(x):
    pivot=next(v for v in x if v)
    return tuple(F(v,pivot) for v in x)


def six_cycle(site):
    edges=[]
    for term in TERMS:
        a,b,c,d=term[site]
        if a*d!=b*c:
            continue
        col=(a,c) if (a,c)!=(0,0) else (b,d)
        row=(a,b) if (a,b)!=(0,0) else (c,d)
        edges.append((direction(col),direction(row)))
    u,v=tuple(map(set,zip(*edges)))
    assert (len(u),len(v),len(set(edges)))==(3,3,6)
    assert all(sum(x==i for x,_ in edges)==2 for i in u)
    assert all(sum(y==i for _,y in edges)==2 for i in v)
    maximum=max(sum(edge in edges for edge in product(uu,vv)) for uu in combinations(u,2) for vv in combinations(v,2))
    assert maximum==3
    return maximum


def brute_round(n):
    # Independent nearest-neighbor rational check on the finite half grid, including ties and overflow.
    if abs(n)>=(65520<<48):
        return np.inf if n>=0 else -np.inf
    x=F(n,2**48)
    i=int(np.searchsorted(GRID.astype(float),float(x)))
    options=GRID[max(0,i-1):min(i+1,len(GRID))]
    val=min(options,key=lambda f:(abs(F(float(f))-x),int(f.view(np.uint16))%2))
    return int(float(val)*2**24)


def main():
    verify_tensor(TERMS)
    assert [six_cycle(j) for j in range(3)]==[3]*3
    pivot=(0,1,1,0)
    terms=transform((pivot,(1,0,1,1),pivot))
    verify_tensor(terms)
    singles=[]
    for side in (0,1):
        raw={next(j for j,v in enumerate(term[side]) if v) for term in terms if sum(map(abs,term[side]))==1}
        assert len(raw)==3
        singles.append(sorted(raw))
    enc=forms(1,0,0,1)
    (lo,hi),_=hidden_ranges(enc)
    alphabet=GRID[lo:hi+1]
    normals=alphabet[(abs(alphabet)>=2**-14) | (alphabet==0)]
    assert (len(alphabet),len(normals),alphabet[0],alphabet[-1])==(6145,4099,-2**-12,2**-12)
    rng=np.random.default_rng(443117)
    # Direct forward enumeration of every real-valued finite half for each selected anchor and code.
    tested=0
    anchors=[(float(a),float(d)) for a,d in zip(rng.choice(GRID,28),rng.choice(GRID,28))]
    for a,d in [(1,1),(-1,1),(0,0),(65504,-65504),(2**-24,-2**-14),*anchors]:
        for x in [0.,2**-12,-2**-12,65504.,float(rng.choice(GRID))]:
            codes=forms(a,x,x,d)
            for j,(l,h) in enumerate(hidden_ranges(codes)):
                p,m,ap,am=(codes[4],codes[6],a,d) if j==0 else (codes[1],codes[5],d,a)
                ok=(rn(GRID.astype(float)+ap)==p) & (rn(GRID.astype(float)-am)==m)
                seq=np.flatnonzero(ok)
                assert np.array_equal(seq,np.arange(l,h+1))
                tested+=1
    round_checks=0
    vals=list(map(float,[GRID[1],-1,-2**-14,-2**-24,0,2**-24,2**-14,1,32,65504]))
    for x in vals:
        i=np.searchsorted(GRID,x)
        for a,b in [(GRID[i-1],GRID[i])] if i else []:
            midpoint=(int(float(a)*2**24)+int(float(b)*2**24))<<23
            for e in (-1,0,1):
                assert round_dot(midpoint+e)==brute_round(midpoint+e)
                round_checks+=1
    for n in [65520<<48, -(65520<<48), (65520<<48)-1,-(65520<<48)+1]:
        assert round_dot(n)==brute_round(n)
        round_checks+=1
    packet_summary={}
    for key,a in [('all_one',np.ones((32,32),np.float16)),('random_normal',rn(rng.normal(size=(32,32)))),
                  ('full_finite_grid',rng.choice(GRID,(32,32))),('random_integer',rn(rng.integers(-16,17,(32,32))))]:
        e,p,bits=side_packet(a)
        assert np.array_equal(restore(e,p),a)
        packet_summary[key]=bits
    # Independently enumerate all compatible input pairs on manageable 2x2 cases, including asymmetric anchors.
    exact_checks=0
    ambiguous=0
    for _ in range(50):
        a,b=rn(rng.uniform(-1,1,(2,2,2)))
        al,ah=bounds(a);bl,bh=bounds(b)
        def choices(l,h):
            return [GRID[np.searchsorted(GRID,u):np.searchsorted(GRID,v)+1].astype(np.float64) for u,v in zip(l,h)]
        for i,j in product(range(2),repeat=2):
            aa=choices(al[i],ah[i]);bb=choices(bl[:,j],bh[:,j])
            if np.prod([len(s) for s in aa+bb])>8192:continue
            dots=[sum(int(k*2**24)*int(v*2**24) for k,v in zip(x,y)) for x in product(*aa) for y in product(*bb)]
            low,high=exact_dot_range(al[i],ah[i],bl[:,j],bh[:,j])
            assert (min(dots),max(dots))==(low,high)
            rounded={brute_round(t) for t in set(dots)}
            assert (len(rounded)==1)==(round_dot(low)==round_dot(high))
            forced, estimate, interval = decode_entry((al,ah),(bl,bh),i,j)
            assert (forced is not None)==(len(rounded)==1)
            assert interval==(float(min(rounded))*2**-24,float(max(rounded))*2**-24)
            extreme = lambda v: max(abs(int(float(v)*2**48)-low),abs(int(float(v)*2**48)-high))
            idx=np.searchsorted(GRID,estimate)
            assert GRID[idx]==estimate
            assert extreme(estimate)==min(extreme(v) for v in GRID[max(0,idx-1):idx+2])
            exact_checks+=1
            ambiguous+=len(rounded)>1
    assert ambiguous>0 and exact_checks>=100
    result=dict(cycle_max_coordinate_edges=3,attained_raw_entries_by_operand=singles,finite_floats=len(GRID),full_alphabet=len(alphabet),zero_and_normals=len(normals),
                minimum_side_bits_8192_including_subnormals=(6145**8192-1).bit_length(),
                minimum_side_bits_8192_zero_and_normals=(4099**8192-1).bit_length(),exhaustive_fiber_tests=tested,
                exact_round_tests=round_checks,exhaustive_output_cells=exact_checks,ambiguous_cells=ambiguous,
                example_lossless_side_bits_32x32=packet_summary)
    (D/'checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
if __name__=='__main__': main()
