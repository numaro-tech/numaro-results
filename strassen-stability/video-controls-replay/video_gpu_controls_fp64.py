"""Separate interleaved CPU FP64 BLAS controls and MPS FP64 support probe."""
import json,os,platform,random,statistics,time
from pathlib import Path
os.environ['PYTORCH_ENABLE_MPS_FALLBACK']='0'
import numpy as np
import torch
from video_gpu_controls import load
HERE=Path(__file__).resolve().parent

def run(a,b,rounded):
    z=a.astype(np.float64)@b.astype(np.float64)
    return z.astype(np.float32) if rounded else z

def main():
    probe={'fallback':os.environ['PYTORCH_ENABLE_MPS_FALLBACK']}
    try:
        z=torch.tensor([1.0],dtype=torch.float64,device='mps')
        torch.mps.synchronize()
        probe.update(supported=True,device=str(z.device),dtype=str(z.dtype))
    except Exception as e:
        probe.update(supported=False,error=f'{type(e).__name__}: {e}')
    panels=[load('original','video-fixture.npz','21733b53e27931ea28e925776e1e816283643784946b6160b9c331c2e8b2b0b6'),load('fresh','video_match-fixture.npz','e95aea3974c143255f37ce2d5b95a2544c6caa492b7ad009224735c076106af3')]
    results={'metadata':{'mps_fp64_probe':probe,'scope':'36-case batch, CPU FP32 input converted to FP64 in timed scope, CPU FP64 BLAS, FP64 native output or FP32 output conversion included','timing':'separate run from GPU timings, two warmups and seven shuffled interleaved samples across two CPU output types, no GPU synchronization','threads':'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1','numpy':np.__version__},'panels':{}}
    rng=random.Random(20261118)
    for p in panels:
        times={k:[] for k in ('cpu_fp64_native','cpu_fp64_round_fp32')};outs={}
        for _ in range(2):
            for k in times:run(p['a'],p['b'],k.endswith('fp32'))
        for _ in range(7):
            order=list(times);rng.shuffle(order)
            for k in order:
                t=time.perf_counter_ns(); z=run(p['a'],p['b'],k.endswith('fp32'));times[k].append((time.perf_counter_ns()-t)/1e6);outs[k]=z
        rows=[]
        for i,target in enumerate(p['target']):
            row={'index':i,'changed':bool(np.any(target)),'methods':{}}
            for k,z in outs.items():
                error=z[i].astype(np.float64)-target
                row['methods'][k]={'peak_normalized':float(np.max(np.abs(error))/p['scale'][i]),'frobenius_normalized':float(np.linalg.norm(error)/p['scale'][i]),'correctly_rounded_fraction':float(np.mean(z[i].astype(np.float32)==target.astype(np.float32)))}
            rows.append(row)
        summaries={}
        for selection in ('all','changed'):
            group=[r for r in rows if selection=='all' or r['changed']]
            summaries[selection]={'count':len(group),'methods':{k:{'mean_peak_normalized':statistics.mean(r['methods'][k]['peak_normalized'] for r in group),'max_peak_normalized':max(r['methods'][k]['peak_normalized'] for r in group),'mean_correctly_rounded_fraction':statistics.mean(r['methods'][k]['correctly_rounded_fraction'] for r in group)} for k in times}}
        results['panels'][p['name']]={'cases':rows,'summaries':summaries,'timings_ms_36_case_batch':{k:{'median':statistics.median(v),'samples':v} for k,v in times.items()}}
    (HERE/'video_gpu_controls_fp64.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps({'probe':probe,'summaries':{k:{'changed':v['summaries']['changed'],'timings':v['timings_ms_36_case_batch']} for k,v in results['panels'].items()}},indent=2))
if __name__=='__main__':main()
