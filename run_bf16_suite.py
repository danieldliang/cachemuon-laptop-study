"""Published arithmetic precision as a separate, faster native GPU experiment."""
import sys
from run_suite import run

if __name__=='__main__':
    run([sys.executable,'benchmark.py','--dtype','bfloat16'],'microbench_bf16.log')
    arms=[('standard',2),('polar',2),('gram',2),('cache',2),('cache',5)]
    for i,seed in enumerate([17,29,43]):
        for method,gamma in arms[i:]+arms[:i]:
            tag=f'bf16_{method}_g{gamma}_s{seed}'
            run([sys.executable,'-u','train.py','--method',method,'--gamma',str(gamma),
                 '--seed',str(seed),'--steps','100','--orth-dtype','bfloat16','--tag',tag],tag+'.log')
    print('BF16 EXPERIMENTS COMPLETED',flush=True)
