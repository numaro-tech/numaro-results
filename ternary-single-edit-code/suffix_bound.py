"""Replay the five-symbol upper bound without relying on a published table."""
from itertools import product
from verify import edit

def decide(words, target):
    adj=[sum(1<<j for j,b in enumerate(words) if edit(a,b)>=3) for a in words]
    nodes=0
    def has(mask,k):
        nonlocal nodes
        nodes+=1
        if k==0:return True
        # Each color class consists of mutually incompatible codewords.
        remaining=mask; branch=[]; colors=0
        while remaining:
            colors+=1; layer=remaining
            while layer:
                bit=layer&-layer;v=bit.bit_length()-1
                if colors>=k:branch.append(v)
                remaining^=bit;layer=(layer^bit)&~adj[v]
        for v in reversed(branch):
            if has(mask&adj[v],k-1):return True
            mask^=1<<v
        return False
    result=has((1<<len(words))-1,target)
    print('length',len(words[0]),'target',target,'exists',result,'nodes',nodes,flush=True)
    return result
if __name__=='__main__':
    words=[''.join(w) for w in product('012',repeat=5)]
    if decide(words,16) or not decide(words,15):
        raise RuntimeError("The five-symbol maximum differs from 15")
