"""Apple GPU trial with stored FP16 inputs, one Strassen level, and direct GEMM control."""
import json
from pathlib import Path
from itertools import product
import numpy as np
import torch
from channel import quadrants

D = Path(__file__).resolve().parent


def join(v):
    return torch.cat([torch.cat(v[:2],1),torch.cat(v[2:],1)],0)


def encode(a,b):
    x,y,z,t = quadrants(a)
    e,f,g,h = quadrants(b)
    left = torch.stack((x+t,z+t,x,t,x+y,z-x,y-t))
    right = torch.stack((e+h,e,f-h,g-e,h,e+f,g+h))
    return left, right


def evaluate(m,wide):
    p,q,r,s,t,u,v = (m.float() if wide else m).unbind()
    return join(((((p-t)+v)+s),r+t,q+s,((r+u)-q)+p)).half()


def trees(v):
    if len(v)==1:
        yield v[0]
        return
    for mask in range(1,2**len(v)-1,2):
        a=[x for j,x in enumerate(v) if mask & (1<<j)]
        b=[x for j,x in enumerate(v) if not mask & (1<<j)]
        for l in trees(a):
            for r in trees(b):
                yield l+r


def oracle(m,ref):
    p,q,r,s,t,u,v=m.unbind()
    low=[]
    counts=[]
    for leaves,target in zip(((p,-t,v,s),(r,t),(q,s),(r,u,-q,p)),quadrants(ref)):
        errors=[abs(x.cpu().numpy().astype(np.float64)-target) for x in trees(leaves)]
        low.append(np.minimum.reduce(errors))
        counts.append(len(errors))
    assert counts==[15,1,1,15]
    return np.block([[low[0],low[1]],[low[2],low[3]]])


def metrics(err,ref):
    return dict(wrong=int(np.count_nonzero(err)),max_abs=float(err.max()),rel_frob=float(np.linalg.norm(err)/np.linalg.norm(ref)))


def swap(x,axis):
    return torch.roll(x,x.shape[axis]//2,axis)


def orientations(a,b):
    for i,k,j in product(range(2),repeat=3):
        aa = swap(a,0) if i else a
        bb = swap(b,1) if j else b
        if k:
            aa,bb=swap(aa,1),swap(bb,0)
        l,r=encode(aa,bb)
        raw=l@r
        out=evaluate(raw,False)
        if i:out=swap(out,0)
        if j:out=swap(out,1)
        yield f'{i}{k}{j}',out


def main():
    assert torch.backends.mps.is_available()
    torch.set_num_threads(1)
    torch.mps.set_per_process_memory_fraction(.15)
    h=np.ones((1,1),dtype=np.float16)
    for _ in range(6):
        h=np.block([[h,h],[h,-h]])
    m=len(h)
    o=np.zeros_like(h)
    base=np.block([[h,o],[o,h]])
    rng=np.random.default_rng(20261118)
    x,y=[rng.choice([-1,1],size=h.shape).astype(np.float16)/np.float16(4096) for _ in range(2)]
    plus=np.block([[h,x],[y,h]]);minus=np.block([[h,-x],[-y,h]])
    out={}
    for name,right in [('identity',np.eye(2*m,dtype=np.float16)),('block_hadamard',base),('dense_hadamard',np.block([[h,h],[h,-h]]))]:
        b=torch.from_numpy(right).to('mps')
        entries=[]
        for label,a in [('plus',plus),('minus',minus)]:
            da=torch.from_numpy(a).to('mps')
            # Exact integer dots for the stored inputs. The right matrices all have integer entries.
            ref=((a.astype(np.float64)*4096).astype(np.int64)@right.astype(np.int64)).astype(np.float64)/4096
            l,r=encode(da,b); prods=l@r
            sig=[t.cpu().numpy().view(np.uint16).copy() for t in (l,prods)]
            if label=='plus':
                first=sig
            else:
                assert all(np.array_equal(f,s) for f,s in zip(first,sig))
            vals={'standard': evaluate(prods,False),'wide_decode':evaluate(prods,True),'native':da@b}
            stats={k:metrics(abs(v.cpu().numpy().astype(float)-ref),ref) for k,v in vals.items()}
            arr=oracle(prods,ref)
            stats['per_entry_tree_oracle']=metrics(arr,ref)
            routes={k:metrics(abs(v.cpu().numpy().astype(float)-ref),ref) for k,v in orientations(da,b)}
            correct=ref.astype(np.float16).astype(np.float64)
            entries.append(dict(sign=label,methods=stats,routes=routes,correct_rounding_floor=metrics(abs(correct-ref),ref)))
        out[name]=dict(identical_operand_bits=True,identical_product_bits=True,entries=entries)
    result=dict(n=2*m,seed=20261118,independent_signs=2*m*m,torch=torch.__version__,checks=out)
    (D/'metal.json').write_text(json.dumps(result,indent=2)+'\n')
    for k,row in out.items():
        item=row['entries'][0]
        print(k,{n:v['wrong'] for n,v in item['methods'].items()},min((v['wrong'],n) for n,v in item['routes'].items()))
if __name__=='__main__': main()
