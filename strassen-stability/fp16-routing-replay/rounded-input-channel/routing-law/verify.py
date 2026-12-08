"""Replay the rounding, switching and zero-error counts. One CPU worker; no GPU needed."""
from collections import Counter
from itertools import product
from math import isqrt, prod
from pathlib import Path
import json
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from channel import GRID, forms, hidden_ranges, quadrants


def bit_vectors(m):
    return list(product((0, 1), repeat=m))


def lane_indices(v):
    v=np.asarray(v)
    m=len(v)
    return np.r_[np.arange(m)+m*v, np.arange(m)+m*(1-v)]


def permute(a, r, s):
    return a[np.ix_(lane_indices(r),lane_indices(s))]


def canonical_codes(a):
    return forms(*quadrants(a))


def counts(a):
    return [hi-lo+1 for lo,hi in hidden_ranges(canonical_codes(a))]


def carrier(mask, anchors, x, y):
    # 1-bit mask: raw diagonals hold anchors and must be exchanged; 0-bit mask: raw diagonals hold x,y.
    return np.block([[np.where(mask,anchors,x),np.where(mask,x,anchors)],
                     [np.where(mask,y,anchors),np.where(mask,anchors,y)]]).astype(np.float16)


def walsh(m):
    return np.array([[1-2*((j&k).bit_count()%2) for k in range(m)] for j in range(m)],dtype=np.int64)


def mix_bits(x, n):
    # (a,b) -> (b,a+b) over F_2; both L and I+L are invertible.
    out=0
    for j in range(0,n,2):
        a,b=(x>>j)&1,(x>>(j+1))&1
        out |= b<<j | (a^b)<<(j+1)
    return out


def fixed_bits(total, messages):
    # Minimum b >= 0 with messages * 2**b >= total.
    return (((total+messages-1)//messages)-1).bit_length()


def spectrum_histogram(m):
    h=walsh(m)
    hist=Counter()
    for start in range(0,1<<m,512):
        keys=np.arange(start,min(start+512,1<<m),dtype=np.int64)
        signs=1-2*((keys[:,None]>>np.arange(m))&1)
        amplitudes=np.sort(abs(signs@h),axis=1)
        for row in amplitudes:
            hist[tuple(row.tolist())]+=1
    return hist


def exact_small(m,q):
    hist=spectrum_histogram(m)
    # For a fixed inner mask, sum the numbers of visible assignments over all row masks.
    messages=(1<<m)*sum(n*prod(q**(m+a)+q**(m-a) for a in profile) for profile,n in hist.items())
    best=max(sum(profile) for profile in hist)
    return dict(m=m,q=q,extra_bits=fixed_bits(q**(2*m*m),messages),
                best_fixed_bits=(q**(m*m-best)-1).bit_length(),best_correlation=best,
                flat_spectra=sum(n for profile,n in hist.items() if set(profile)=={isqrt(m)}))


def bits_64(q):
    # Primary enumeration by Preneel, Chapter 8. The published integer is an input, not re-enumerated here.
    bent=5_425_430_528
    assert q>=4096
    fixed=q**3584
    lo=fixed_bits(fixed, (1<<64)*(bent+(1<<18)+1))
    hi=fixed_bits(fixed, (1<<64)*bent)
    assert lo==hi
    return dict(q=q,free_route_bits=192,extra_bits=lo,best_fixed_bits=(fixed-1).bit_length(),
                without_free_output_column_tag=lo+64)


def carrier_witness(m, seed):
    rng=np.random.default_rng(seed)
    h=walsh(m);dim=m.bit_length()-1
    mask=(h<0).astype(np.int64)
    anchor=h[:,[mix_bits(x,dim) for x in range(m)]]
    z=np.zeros((m,m))
    base=carrier(mask,anchor,z,z)
    gram=base.astype(np.int64)@base.astype(np.int64).T
    assert np.array_equal(gram,m*np.eye(2*m,dtype=np.int64))
    s=np.array([sum((k>>j & 3)==3 for j in range(0,dim,2))%2 for k in range(m)])
    w=h@(1-2*s)
    assert np.all(abs(w)==isqrt(m))
    r=(w<0).astype(int)
    hidden=(r[:,None]^s)!=mask
    lost=2*int(hidden.sum())
    assert lost==m*m-m*isqrt(m)
    x,y=(rng.choice((-1,1),(m,m))*2.**-12 for _ in range(2))
    a=carrier(mask,anchor,x,y)
    alt=carrier(mask,anchor,np.where(hidden,-x,x),np.where(hidden,-y,y))
    assert (a!=alt).sum()==lost
    aa,ab=permute(a,r,s),permute(alt,r,s)
    ca,cb=canonical_codes(aa),canonical_codes(ab)
    assert all(np.array_equal(i.view(np.uint16),j.view(np.uint16)) for i,j in zip(ca,cb))
    # With B=I the exact required product is A. Verify the same legal row/inner/output permutations.
    t=rng.integers(2,size=m)
    eye=np.eye(2*m,dtype=np.int64)
    fixed=(aa.astype(np.float64)*4096).astype(np.int64)
    assert np.array_equal(fixed@permute(eye,s,t),permute(a,r,t).astype(np.float64)*4096)
    # Nominal 0/anchor instance: all surviving non-singletons have exactly 6145 numeric possibilities.
    c=counts(permute(base,r,s))
    assert all(np.array_equal(np.where(hidden,6145,1),v) for v in c)
    return dict(m=m,identical_fp16_left_operands=7,changed_inputs=lost,best_hidden_sites=lost//2,
                base_gram_diagonal=m)


def reduction_checks():
    cases=0
    for bits in bit_vectors(4):
        mask=np.array(bits).reshape(2,2)
        base=carrier(mask,np.ones((2,2)),np.zeros((2,2)),np.zeros((2,2)))
        for r,s in product(bit_vectors(2),repeat=2):
            lost=(np.bitwise_xor.outer(r,s)!=mask)
            for v in counts(permute(base,r,s)):
                assert np.array_equal(v,np.where(lost,6145,1))
            cases+=1
    # The two-sided weighted law on ordinary data including ties. Compare exact integer multiplicities.
    rng=np.random.default_rng(57219)
    for _ in range(4):
        a,b=(rng.normal(size=(6,6)).astype(np.float16) for _ in range(2))
        zero,one=np.zeros(3,int),np.ones(3,int)
        def local(x):
            return [prod(counts(permute(x,zero,v))) for v in (zero,one)]
        aa,bb=local(a),local(b)
        for _ in range(16):
            r,s,t=rng.integers(2,size=(3,3))
            for x,table,lane,other in ((a,aa,r,s),(b,bb,s,t)):
                fit=np.where(np.bitwise_xor.outer(lane,other),table[1],table[0])
                assert np.array_equal(fit,prod(counts(permute(x,lane,other))))
            cases+=1
    return cases


def matching_check(routes):
    m=2;q=2
    mask=np.array([[0,0],[0,1]])
    states=list(product((0,1),repeat=8))
    labels={}; edges=[]; lengths=[]
    for state in states:
        x,y=(np.array(p).reshape(m,m) for p in (state[:4],state[4:]))
        a=carrier(mask,np.ones((m,m)),(1-2*x)/4096,(1-2*y)/4096)
        row=[]
        for route in routes:
            r,s,t=route
            code=tuple(np.stack(canonical_codes(permute(a,r,s))).ravel())
            label=(route,code)
            row.append(labels.setdefault(label,len(labels)))
        edges.append(row)
    theoretical=sum(q**(2*int((np.bitwise_xor.outer(r,s)==mask).sum())) for r,s,t in routes)
    assert theoretical==len(labels)
    b=fixed_bits(len(states),len(labels))
    for extra in sorted({b,max(0,b-1)}):
        copies=1<<extra
        cols=np.array(edges)[:,:,None]*copies+np.arange(copies)
        rows=np.repeat(np.arange(len(states)),len(routes)*copies)
        graph=csr_matrix((np.ones(rows.size,dtype=np.int8),(rows,cols.ravel())),
                         shape=(len(states),len(labels)*copies))
        matched=int((maximum_bipartite_matching(graph,perm_type='column')>=0).sum())
        assert (matched==len(states))==(extra>=b)
        lengths.append([extra,matched])
    return dict(route_count=len(routes),inputs=len(states),distinct_messages=len(labels),min_extra_bits=b,
                matched_by_bits=lengths)


def main():
    z=(0,0);o=(1,1)
    routes=list(product(bit_vectors(2),repeat=3))
    small=[exact_small(m,4099) for m in (4,16)]
    assert [v['flat_spectra'] for v in small]==[8,896]
    result=dict(finite_checks=reduction_checks(),exact_walsh_small=small,
                witness=[carrier_witness(m,817) for m in (4,16,64)],adaptive_bits_64=[bits_64(q) for q in (4099,6145)],
                hall_matching=[matching_check(rs) for rs in ([(z,o,z)],[(z,o,z),(o,z,z)],routes)])
    (ROOT/'checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
