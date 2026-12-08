"""Out-of-family finite checks of exact ambiguity certificates and input-count routing."""
from collections import Counter
from itertools import product
from pathlib import Path
import json
import argparse
import numpy as np
import torch
from channel import bounds, bounds_from_forms, decode_entry, GRID, round_dot, rn
from metal import encode, orientations

D=Path(__file__).resolve().parent
N=64
SEEDS=(99276037,1703027,12211831,9487163,67320193,43133773)


def generate(rng,panel):
    shape=(N,N)
    if panel=='normal':
        return rn(rng.standard_normal(shape))
    if panel=='positive':
        return rn(rng.uniform(0,1,shape))
    if panel=='integer':
        return rn(rng.integers(-8,9,shape))
    return rn(rng.choice([-1,1],shape)*rng.uniform(.5,1,shape)*np.exp2(rng.integers(-7,6,shape)))


def scores(x):
    out={}
    for i,j in product(range(2),repeat=2):
        l,h=bounds(np.roll(x,(i*N//2,j*N//2),(0,1)))
        size=np.searchsorted(GRID,h)-np.searchsorted(GRID,l)+1
        out[i,j]=sum(int(count)*np.log2(radix) for radix,count in zip(*np.unique(size,return_counts=True)))
    return out


def main(confirmation):
    assert torch.backends.mps.is_available()
    torch.set_num_threads(1)
    torch.mps.set_per_process_memory_fraction(.15)
    seeds = (9824971,2057861,3789731,7851043,4511321,2971387) if confirmation else SEEDS
    rows=[]
    for panel in ('normal','positive','integer','wide_range'):
        for seed in seeds:
            rng=np.random.default_rng(seed)
            a,b=(generate(rng,panel) for _ in range(2))
            # Integer products are exact for these panels on a common grid; guard the accumulator bound.
            ai=(a.astype(float)*2**24).astype(np.int64)
            bi=(b.astype(float)*2**24).astype(np.int64)
            # Strip common powers of two to avoid int64 overflow for high-dynamic-range panels.
            def strip(t):
                mask=int(np.bitwise_or.reduce(np.abs(t).ravel()))
                factor=mask & -mask
                return t//factor,factor
            ai,fa=strip(ai);bi,fb=strip(bi)
            assert int(abs(ai).max())*int(abs(bi).max())*N<2**63
            dots=ai@bi
            refs=np.array([round_dot(int(v)*fa*fb) for v in dots.flat],dtype=np.float64).reshape(N,N)*2**-24
            da,db=(torch.tensor(t,device='mps') for t in (a,b))
            outputs={k:v.cpu().numpy().astype(float) for k,v in orientations(da,db)}
            standard=outputs['000']
            outputs['native']=(da@db).cpu().numpy().astype(float)
            raw_a,raw_b=scores(a),scores(b)
            bits={f'{i}{k}{j}':float(raw_a[i,k]+raw_b[k,j]) for i,k,j in product(range(2),repeat=3)}
            route=min(bits,key=bits.get)
            peaks={k:float(np.abs(v-refs).max()) for k,v in outputs.items()}
            count=Counter()
            left,right=encode(da,db)
            inputs_l=bounds_from_forms(left.cpu().numpy())
            # Translate the right GPU operand stack into the canonical channel order.
            inputs_r=bounds_from_forms(right.cpu().numpy()[[0,6,1,4,5,3,2]])
            for cpu,device in zip((*bounds(a),*bounds(b)),(*inputs_l,*inputs_r)):
                assert np.array_equal(cpu,device)
            for pos in rng.choice(N*N,48,replace=False):
                i,j=divmod(int(pos),N)
                forced,midpoint,(low,high)=decode_entry(inputs_l,inputs_r,i,j)
                unique=forced is not None
                if unique:
                    assert forced==refs[i,j]
                clipped=min(high,max(low,standard[i,j]))
                clipped_native=min(high,max(low,outputs['native'][i,j]))
                assert abs(clipped-refs[i,j])<=abs(standard[i,j]-refs[i,j])
                count['clip_improved']+=int(abs(clipped-refs[i,j])<abs(standard[i,j]-refs[i,j]))
                count['clip_worsened']+=int(abs(clipped-refs[i,j])>abs(standard[i,j]-refs[i,j]))
                count['clip_wrong']+=int(clipped!=refs[i,j])
                count['native_clip_wrong']+=int(clipped_native!=refs[i,j])
                count['midpoint_wrong']+=int(midpoint!=refs[i,j])
                count['midpoint_fixed']+=int(midpoint==refs[i,j] and standard[i,j]!=refs[i,j])
                count['midpoint_regressed']+=int(midpoint!=refs[i,j] and standard[i,j]==refs[i,j])
                count['native_wrong']+=int(outputs['native'][i,j]!=refs[i,j])
                repaired=forced if unique else standard[i,j]
                count['wrong_after_certified_repair']+=int(repaired!=refs[i,j])
                count['previously_correct_damaged']+=int(repaired!=refs[i,j] and standard[i,j]==refs[i,j])
                count['unique' if unique else 'ambiguous']+=1
                if standard[i,j]!=refs[i,j]:
                    count['standard_wrong_unique' if unique else 'standard_wrong_ambiguous']+=1
            rows.append(dict(panel=panel,seed=seed,route=route,bits=bits,peaks=peaks,counts=count))
    result={'n':N,'seeds':seeds,'sampled_entries_per_pair':48,'rows':rows,'summary':{}}
    for panel in ('normal','positive','integer','wide_range','all'):
        values=[r for r in rows if panel=='all' or r['panel']==panel]
        counts=sum((Counter(r['counts']) for r in values),Counter())
        comparisons={}
        for comparator in ('000','native'):
            diff=[np.sign(r['peaks'][r['route']]-r['peaks'][comparator]) for r in values]
            comparisons[comparator]=[diff.count(-1),diff.count(0),diff.count(1)]
        for key in ('native_wrong','native_clip_wrong','clip_wrong','clip_worsened','previously_correct_damaged','standard_wrong_unique','standard_wrong_ambiguous'):
            counts.setdefault(key,0)
        result['summary'][panel]=dict(counts=counts,route_lower_equal_higher_peak=comparisons)
    (D/('confirmation.json' if confirmation else 'panels.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['summary'],indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--confirmation',action='store_true')
    main(parser.parse_args().confirmation)
