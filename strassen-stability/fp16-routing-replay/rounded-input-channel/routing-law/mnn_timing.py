"""Compare unmodified MNN v3.6.2 CPU paths for the same Walsh-weight convolution."""
import argparse
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np
from mnn_probe import run


def measure(n,signed):
    methods=('embedded','gather') if signed else ('embedded','default')
    jobs={api:run(n,'Low',signed,api,walsh=not signed,keep=True) for api in methods}
    rng=random.Random(32117)
    order=list(jobs)
    samples={k:[] for k in jobs}
    wrong={}
    for rep in range(15):
        rng.shuffle(order)
        for api in order:
            interpreter,session,src,x,y,ref=jobs[api]
            x.copyFrom(src)
            start=time.perf_counter_ns()
            interpreter.runSession(session)
            elapsed=(time.perf_counter_ns()-start)/1e6
            if rep>=3:
                samples[api].append(elapsed)
            if rep==14:
                interpreter.getSessionOutput(session).copyToHostTensor(y)
                wrong[api]=int((np.asarray(y.getNumpyData()).reshape(ref.shape)!=ref.astype(np.float16).astype(np.float32)).sum())
    return dict(n=n,wrong=wrong,median_ms={k:statistics.median(v) for k,v in samples.items()},samples_ms=samples)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument("--signed-permutation",action="store_true")
    signed=parser.parse_args().signed_permutation
    rows=[measure(n,signed) for n in (256,512,1024)]
    Path(__file__).with_name('mnn-gather.json' if signed else 'mnn-timing.json').write_text(json.dumps(rows,indent=2)+'\n')
    for row in rows:print(row['n'],row['wrong'],row['median_ms'])
