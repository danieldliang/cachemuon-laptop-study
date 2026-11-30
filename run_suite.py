"""Run sequentially so independent methods never contend for the GPU."""
import argparse, subprocess, sys
from pathlib import Path

def run(cmd, log):
    print('RUN', ' '.join(cmd),flush=True)
    with Path('results',log).open('w',encoding='utf-8') as f:
        process=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                 text=True,encoding='utf-8',errors='replace')
        for line in process.stdout:
            f.write(line);f.flush()
            if 'step=' in line or 'trial' in line or 'Traceback' in line:
                print(line.rstrip(),flush=True)
        code=process.wait()
        if code: raise RuntimeError(f'{cmd} failed with exit code {code}: see {log}')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--extra-fp32-training',action='store_true')
    args=ap.parse_args()
    run([sys.executable,'validate.py'],'validation.log')
    run([sys.executable,'benchmark.py'],'microbench.log')
    run([sys.executable,'run_bf16_suite.py'],'bf16_suite.log')
    run([sys.executable,'diagnose_precision.py'],'precision_diagnostics.log')
    run([sys.executable,'-u','train.py','--method','gram','--steps','20','--tag','pilot_gram'],
        'pilot_gram.log')
    run([sys.executable,'-u','train.py','--method','cache','--gamma','5','--steps','20',
         '--tag','pilot_cache_g5'],'pilot_cache_g5.log')
    if args.extra_fp32_training:
        arms=[('standard',2),('polar',2),('gram',2),('cache',2),('cache',5)]
        for i,seed in enumerate([17,29,43]):
            for method,gamma in arms[i:]+arms[:i]:
                run([sys.executable,'-u','train.py','--method',method,'--gamma',str(gamma),
                     '--seed',str(seed),'--steps','100'],f'{method}_g{gamma}_s{seed}.log')
    print('ALL EXPERIMENTS COMPLETED',flush=True)
