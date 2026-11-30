"""Short GPT-2 Small CUDA pilot. Not an OpenWebText/convergence reproduction."""
import argparse, csv, dataclasses, hashlib, json, os, platform, random, time
from pathlib import Path
import numpy as np
import tiktoken
import torch
from model import GPT, GPTConfig
from optimizers import MatrixMuon, costs

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--method', choices=['standard','polar','gram','cache'],default='gram')
    ap.add_argument('--gamma',type=float,default=2.)
    ap.add_argument('--seed',type=int,default=17)
    ap.add_argument('--steps',type=int,default=100)
    ap.add_argument('--batch',type=int,default=2)
    ap.add_argument('--seq',type=int,default=128)
    ap.add_argument('--lr',type=float,default=.001)
    ap.add_argument('--tag',default='')
    ap.add_argument('--orth-dtype',choices=['float32','bfloat16'],default='float32')
    args=ap.parse_args()
    assert torch.cuda.is_available(), 'Native CUDA GPU is required.'
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    text=Path('data/input.txt').read_text(encoding='utf-8')
    os.environ['TIKTOKEN_CACHE_DIR']=str(Path('data/tiktoken-cache').resolve())
    enc=tiktoken.get_encoding('gpt2')
    split=int(.9*len(text))
    train=torch.tensor(enc.encode_ordinary(text[:split]),device='cuda')
    val=torch.tensor(enc.encode_ordinary(text[split:]),device='cuda')
    gen=torch.Generator(device='cuda').manual_seed(args.seed+1000)
    # Precomputed matched minibatches for every method, including identical holdout windows.
    starts=torch.randint(len(train)-args.seq-1,(args.steps,args.batch),generator=gen,device='cuda')
    vg=torch.Generator(device='cuda').manual_seed(778)
    vstarts=torch.randint(len(val)-args.seq-1,(8,args.batch),generator=vg,device='cuda')
    offsets=torch.arange(args.seq,device='cuda')
    def batch(data, ix):
        indices=ix[:,None]+offsets
        return data[indices],data[indices+1]
    config=GPTConfig(block_size=1024,vocab_size=50257,n_layer=12,n_head=12,
                     n_embd=768,dropout=0.,bias=False)
    model=GPT(config).cuda()
    matrices=[p for n,p in model.named_parameters() if p.ndim==2 and '.h.' in n]
    mids={id(p) for p in matrices}
    auxiliary=[p for p in model.parameters() if id(p) not in mids]
    opt=MatrixMuon(matrices,method=args.method,gamma=args.gamma,lr=args.lr,
                   orth_dtype=getattr(torch,args.orth_dtype))
    adam=torch.optim.AdamW(auxiliary,lr=.002,betas=(.9,.999),weight_decay=1e-4,fused=True)
    initial_hash=hashlib.sha256(matrices[0].detach().cpu().numpy().tobytes()).hexdigest()
    @torch.no_grad()
    def evaluate():
        model.eval()
        losses=[]
        for ix in vstarts:
            x,y=batch(val,ix)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                _,loss=model(x,y)
            losses.append(loss)
        result=torch.stack(losses).mean().item()
        model.train()
        return result
    initial_val=evaluate()
    torch.cuda.reset_peak_memory_stats()
    rows=[]; evals=[dict(step=0,val_loss=initial_val)]
    total_seconds=0.
    tag=args.tag or f'{args.method}_g{args.gamma:g}_s{args.seed}'
    for lo in range(0,args.steps,10):
        torch.cuda.synchronize(); begin=time.perf_counter()
        events=[]
        for step in range(lo,min(lo+10,args.steps)):
            e=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
            x,y=batch(train,starts[step])
            model.zero_grad(set_to_none=True)
            e[0].record()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                _,loss=model(x,y)
            loss.backward()
            e[1].record()
            opt.step(); adam.step()
            e[2].record()
            events.append((step,e,loss.detach(),opt.hits,opt.probes,opt.flops))
        torch.cuda.synchronize(); elapsed=time.perf_counter()-begin
        total_seconds+=elapsed
        for step,e,loss,hits,probes,flops in events:
            rows.append(dict(step=step+1,loss=loss.item(),
                fwbw_gpu_ms=e[0].elapsed_time(e[1]), optimizer_gpu_ms=e[1].elapsed_time(e[2]),
                hits=hits,probes=probes,orth_flops=flops,
                block_wall_seconds=elapsed,block_start=lo+1))
        if (lo+10)%50==0 or lo+10>=args.steps:
            vl=evaluate(); evals.append(dict(step=rows[-1]['step'],val_loss=vl))
            print(f'{tag} step={rows[-1]["step"]} train={rows[-1]["loss"]:.4f} val={vl:.4f} block_s={elapsed:.3f} hits={opt.hits}/{opt.probes}',flush=True)
    stem=Path('results')/tag
    with stem.with_suffix('.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    warm=rows[10:]
    warm_blocks={r['block_start']:r['block_wall_seconds'] for r in warm}
    baseline=sum(costs(p.shape)['gram'] for p in matrices)*args.steps
    summary=dict(args=vars(args), model=dataclasses.asdict(config),
        parameters=sum(p.numel() for p in model.parameters()), matrix_count=len(matrices),
        matrix_shapes=[list(p.shape) for p in matrices],
        device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
        python=platform.python_version(),system=platform.platform(),
        forward_backward_dtype='bfloat16 autocast',orthogonalization_dtype=args.orth_dtype+'; TF32 disabled',
        data_sha256=hashlib.sha256(Path('data/input.txt').read_bytes()).hexdigest(),
        initial_matrix_sha256=initial_hash,train_tokens=len(train),val_tokens=len(val),
        training_tokens_processed=args.steps*args.batch*args.seq,
        total_training_wall_seconds=total_seconds,
        steady_ms_per_step=1000*sum(warm_blocks.values())/len(warm),
        steady_optimizer_ms=float(np.median([r['optimizer_gpu_ms'] for r in warm])),
        steady_fwbw_ms=float(np.median([r['fwbw_gpu_ms'] for r in warm])),
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        hits=opt.hits,probes=opt.probes,hit_rate=opt.hits/max(1,opt.probes),
        orth_flops=opt.flops,gram_baseline_flops=baseline,
        orth_flop_savings_vs_gram=1-opt.flops/baseline,evals=evals)
    stem.with_suffix('.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k not in ['matrix_shapes','model']},indent=2),flush=True)

if __name__=='__main__': main()
