"""Reconstruct the witness from its six archived HKS coefficient records."""
import itertools, json
from pathlib import Path
from fractions import Fraction as F
R = Path(__file__).resolve().parent

def trans(rows, m, n):
    return [[row[i*n+j] for j in range(n) for i in range(m)] for row in rows]


def orient(scheme, rotation, reflected=False):
    dims, sides = scheme
    dims = dims[rotation:] + dims[:rotation]
    sides = sides[rotation:] + sides[:rotation]
    if reflected:
        m,k,n = dims
        return [n,k,m], [trans(sides[1],k,n),trans(sides[0],m,k),trans(sides[2],n,m)]
    return dims,sides


def constant(scheme):
    dims,sides = scheme
    return dims,[[[(F(x),()) for x in row] for row in side] for side in sides]

def export(formula, scales):
    dims, sides = formula
    assert dims == [3,3,3] and len(scales) == 6
    axes = [[F(1),*scales[i:i+2]] for i in (0,2,4)]
    factors = []
    for i,side in enumerate(sides):
        mult = [a/b for a in axes[i] for b in axes[(i+1)%3]]
        factors.append([[str(coef*s) for (coef,_),s in zip(term,mult)] for term in side])
    return dict(domain="Q",dimensions=dims,U=factors[0],V=factors[1],W=trans(factors[2],3,3))

def exact_scheme(r,data):
    raw=json.loads(data)['terms'][str(r['idx'])]
    f=constant(([3,3,3],[[[raw[27*t+9*(j//3)+3*s+j%3] for j in range(9)] for t in range(23)] for s in range(3)]))
    sc=export(orient(f,r['rot']),list(map(F,r['sc'])))
    a,b,w=[[[F(v) for v in row] for row in sc[k]] for k in 'UVW']
    def take(rows,ix):return [[row[j] for j in ix] for row in rows]
    def tr(rows):return take(rows,[i%3*3+i//3 for i in range(9)])
    if r.get('transpose'):a,b,w=tr(b),tr(a),tr(w)
    p,q=r.get('p',[0,1,2]),r.get('q',[0,1,2]);assert sorted(p)==sorted(q)==[0,1,2]
    a,b,w=take(a,[3*p[i]+h for i,h in itertools.product(range(3),repeat=2)]),take(b,[3*h+q[j] for h,j in itertools.product(range(3),repeat=2)]),take(w,[3*i+j for i in p for j in q])
    return dict(domain='Q',dimensions=[3,3,3],**{k:[[str(v) for v in row] for row in side] for k,side in zip('UVW',(a,b,w))})
