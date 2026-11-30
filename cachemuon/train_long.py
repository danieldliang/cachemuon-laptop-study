"""Checkpointed GPT-2 Small/OpenWebText training on one CUDA GPU.

Muon updates the attention and MLP matrices; AdamW updates everything else.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse, dataclasses, hashlib, json, math, platform, random, subprocess, time, traceback
from pathlib import Path
import numpy as np
import torch
from cachemuon.checkpointing import Checkpoints,atomic_json,cpu_tree,ProcessLock,sha256,process_stamp
from cachemuon.data import FILES,FINGERPRINT,VAL_TOKENS,batch_starts,read_windows
from cachemuon.model import GPT,GPTConfig
from cachemuon.optimizers import Muon

class NumericalFailure(RuntimeError):pass

def lr_factor(step,steps):
    fraction=step/steps
    return 1. if fraction<=.4 else max(.05,1.-.95*(fraction-.4)/.6)

class Corpus:
    """Local memory-mapped tokens. Preflight verifies train.bin's SHA-256."""
    def __init__(self,root):
        self.root=Path(root)
        self.meta=json.loads((self.root/'data_manifest.json').read_text())
        if not self.meta.get('complete') or self.meta['fingerprint']!=FINGERPRINT:
            raise RuntimeError('Data is not ready; run python -m cachemuon.prepare_openwebtext')
        for name,info in FILES.items():
            if (self.root/name).stat().st_size!=info['bytes']:raise RuntimeError(f'Wrong size: {name}')
        if sha256(self.root/'val.bin')!=FILES['val.bin']['sha256']:
            raise RuntimeError('val.bin is damaged; run python -m cachemuon.prepare_openwebtext')
        self.tokens=np.memmap(self.root/'train.bin',dtype='<u2',mode='r')
        self.val=np.memmap(self.root/'val.bin',dtype='<u2',mode='r',shape=(VAL_TOKENS,))
        self.offsets=np.arange(1025,dtype=np.int64)
        vg=np.random.default_rng(778)
        self.valstarts=vg.integers(0,len(self.val)-1025,size=(25,8))

    def batch(self,step):
        data=read_windows(self.tokens,batch_starts(step))
        return torch.from_numpy(data).pin_memory().to('cuda',non_blocking=True)

def cache_stats(before,after):
    """Hit rates for one step and the whole run; None when no cache was checked."""
    rate=lambda hits,probes:hits/probes if probes else None
    hits=after['hits']-before['hits'];probes=after['probes']-before['probes']
    return dict(step_hits=hits,step_probes=probes,hit_rate=rate(hits,probes),
                cumulative_hit_rate=rate(after['hits'],after['probes']))

def add_times(table,rows):
    """Add matrix times to a table of {result: {shape: {count, total_ms}}}."""
    for row in rows:
        entry=table.setdefault(row['result'],{}).setdefault(row['shape'],dict(count=0,total_ms=0.))
        entry['count']+=1;entry['total_ms']+=row['ms']

def summarize_times(table):
    """Count, total and mean per result, overall and for each shape."""
    def stats(entries):
        count=sum(e['count'] for e in entries);total=sum(e['total_ms'] for e in entries)
        return dict(count=count,total_ms=total,mean_ms=total/count)
    return {result:dict(**stats(list(shapes.values())),
                        by_shape={shape:stats([e]) for shape,e in shapes.items()})
            for result,shapes in table.items()}

def matrix_columns(rows):
    """One compact list per field, in matrices.json order."""
    digits=lambda value:None if value is None else float(f'{value:.6g}')
    return dict(matrix=[r['matrix'] for r in rows],result=[r['result'] for r in rows],
                ms=[digits(r['ms']) for r in rows],residual=[digits(r['residual']) for r in rows],
                residual_status=[r['residual_status'] for r in rows],
                cache_age=[r['cache_age'] for r in rows])

def driver_info(uuid=None):
    """nvidia-smi details. A failure is recorded, never fatal."""
    fields=['driver_version','power.limit','clocks.max.sm','clocks.max.memory']
    command=['nvidia-smi','--query-gpu='+','.join(fields),'--format=csv,noheader']
    if uuid:command.append(f'--id=GPU-{uuid}')
    try:
        out=subprocess.run(command,capture_output=True,text=True,timeout=20,check=True).stdout
        return dict(zip(fields,[v.strip() for v in out.strip().splitlines()[0].split(',')]))
    except (OSError,subprocess.SubprocessError,IndexError) as exc:
        return dict(error=type(exc).__name__)

def system_info():
    """Hardware and software details, without the hostname, username or GPU ID."""
    info=dict(os=platform.system(),os_release=platform.release(),machine=platform.machine(),
        python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
        cuda=torch.version.cuda,cpu_count=os.cpu_count(),cpu_model=None,ram_gib=None)
    try:
        info['cpu_model']=next((line.split(':',1)[1].strip() for line in
            Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),None)
        info['ram_gib']=os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')/2**30
    except (OSError,ValueError):pass
    if torch.cuda.is_available():
        gpu=torch.cuda.get_device_properties(torch.cuda.current_device())
        info.update(gpu=gpu.name,gpu_memory_gib=gpu.total_memory/2**30,
            visible_gpus=torch.cuda.device_count(),cudnn=torch.backends.cudnn.version(),
            bf16_supported=torch.cuda.is_bf16_supported(),
            tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
            nvidia_smi=driver_info(getattr(gpu,'uuid',None)))
    return info

def percent(rate):
    return 'n/a' if rate is None else f'{rate:.1%}'

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',required=True)
    ap.add_argument('--microbatch',type=int)
    ap.add_argument('--resume',default='auto',help='auto, latest, previous, or a verified slot path')
    ap.add_argument('--max-steps',type=int,help='Intentional checkpointed smoke-stop, without changing target schedule')
    ap.add_argument('--max-attempt-seconds',type=float)
    args=ap.parse_args();cfg=json.loads(Path(args.config).read_text())
    identity=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    root=Path(cfg['run_dir']);root.mkdir(parents=True,exist_ok=True)
    try:lock=ProcessLock(root/'.training.lock')
    except RuntimeError as exc:
        print(str(exc),flush=True);raise SystemExit(46)
    manager=Checkpoints(root,identity)
    atomic_json(root/'config.json',cfg)
    micro=args.microbatch or cfg.get('microbatch',4)
    attempt=f'{os.getpid()}-{int(time.time())}'
    created=process_stamp(os.getpid())
    code_hashes={name:sha256(Path(__file__).parent/name) for name in
                 ['train_long.py','data.py','model.py','optimizers.py','checkpointing.py']}
    state_step=0;last_val=None;start_wall=time.time()
    def status(state,**extra):
        atomic_json(root/'status.json',dict(state=state,pid=os.getpid(),attempt=attempt,
            step=state_step,target_steps=cfg['steps'],tokens=state_step*32768,process_created=created,
            target_tokens=cfg['steps']*32768,time=time.time(),microbatch=micro,
            last_val_loss=last_val,**extra))
    try:
        if (Path(cfg['study_root'])/'STOP').exists():
            # A paused project must not initialize CUDA or take another update.
            candidates=manager.candidates()
            if candidates:
                state_step=candidates[0][0];last_val=candidates[0][2].get('val_loss')
            status('paused');return
        status('initializing')
        assert torch.cuda.is_available(),'CUDA is required'
        torch.set_num_threads(4)
        torch.cuda.set_per_process_memory_fraction(.85)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.manual_seed(cfg.get('seed',42));np.random.seed(cfg.get('seed',42));random.seed(cfg.get('seed',42))
        assert 1<=micro<=32 and 32%micro==0
        corpus=Corpus(cfg['data_dir'])
        if corpus.meta['fingerprint']!=cfg['data_fingerprint']:
            raise ValueError('Data identity differs from configured study')
        config=GPTConfig(block_size=1024,vocab_size=50257,n_layer=12,n_head=12,
                         n_embd=768,dropout=0.,bias=False)
        model=GPT(config).cuda()
        named=[(n,p) for n,p in model.named_parameters() if p.ndim==2 and '.h.' in n]
        matrices=[p for _,p in named]
        atomic_json(root/'matrices.json',[dict(matrix=i,name=n,shape=list(p.shape))
                                          for i,(n,p) in enumerate(named)])
        system=system_info()
        with (root/'system.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(dict(attempt=attempt,time=time.time(),microbatch=micro,
                                    code_sha256=code_hashes,**system))+'\n')
        mids={id(p) for p in matrices}
        auxiliary=[p for p in model.parameters() if id(p) not in mids]
        opt=Muon(matrices,cfg['method'],gamma=cfg.get('gamma',5.),lr=.001)
        orth_dtype=str(opt.dtype).removeprefix('torch.')
        adam=torch.optim.AdamW(auxiliary,lr=.002,betas=(.9,.999),weight_decay=1e-4,fused=True)
        completed=0;history=[];totals=dict(wall_seconds=0.,training_seconds=0.,muon_seconds=0.,adamw_seconds=0.,
            peak_allocated_gib=0.,nonfinite_residuals=0,matrix_times={},checkpoint_seconds=0.,validation_seconds=0.,data_wait_seconds=0.)
        keep_steps=set(cfg.get('keep_checkpoints',[]))
        loaded,meta=manager.load(args.resume)
        if loaded:
            model.load_state_dict(loaded['model']);opt.load_state_dict(loaded['optimizer'])
            adam.load_state_dict(loaded['aux_optimizer']);opt.restore_counters(loaded['counters'])
            torch.set_rng_state(loaded['rng_cpu']);torch.cuda.set_rng_state_all(loaded['rng_cuda'])
            np.random.set_state(loaded['rng_numpy']);random.setstate(loaded['rng_python'])
            completed=loaded['step'];history=loaded['validation_history'];totals=loaded['totals']
            last_val=loaded.get('val_loss');state_step=completed
            manager.event('resume_runtime',microbatch=micro,orth_dtype=orth_dtype)
            del loaded
            # Finish a permanent copy if a crash interrupted it after the slot was saved.
            if completed in keep_steps:manager.keep(meta)
        elif any(root.glob('slot*.pt')):
            raise RuntimeError('Existing checkpoint files have no valid matching fallback; refusing silent restart')
        previous_wall=totals['wall_seconds']
        def wall_seconds():
            # All attempts up to their last checkpoint, plus this one; no downtime.
            return previous_wall+time.time()-start_wall
        def time_summary():
            return (f'training={totals["training_seconds"]/3600:.3f}h '
                    f'wall={wall_seconds()/3600:.3f}h')
        found_inf=torch.zeros((),device='cuda');inverse_scale=torch.ones((),device='cuda')
        trainable=list(model.parameters())
        def finalize():
            totals['wall_seconds']=wall_seconds()
            summary=dict(complete=True,identity=identity,config=cfg,step=completed,tokens=completed*32768,
                validation_history=history,final_val_loss=last_val,best=json.loads((root/'best.json').read_text()),
                counters=opt.counters(),totals=totals,
                cumulative_hit_rate=opt.hits/opt.probes if opt.probes else None,
                total_training_seconds=totals['training_seconds'],
                total_wall_seconds=totals['wall_seconds'],
                peak_allocated_gib=totals['peak_allocated_gib'],
                matrix_times=summarize_times(totals['matrix_times']),system=system,
                orth_dtype=orth_dtype,device=torch.cuda.get_device_name(),torch=torch.__version__,
                run_elapsed_seconds=time.time()-start_wall,code_sha256=code_hashes,
                model_config=dataclasses.asdict(config))
            atomic_json(root/'summary.json',summary);status('complete')
            print(f'{cfg["name"]} complete: {time_summary()} '
                  f'hit_rate={percent(summary["cumulative_hit_rate"])}',flush=True)
        def save():
            status('checkpointing')
            begin=time.perf_counter();torch.cuda.synchronize()
            totals['wall_seconds']=wall_seconds()
            if completed:   # training and validation peak, across all attempts
                totals['peak_allocated_gib']=max(totals['peak_allocated_gib'],
                                                 torch.cuda.max_memory_allocated()/2**30)
            # torch.save stages one CUDA storage at a time. Keeping GPU state
            # references avoids constructing a second 1+GB CPU snapshot and
            # preserves tied aliases; no optimizer work runs during this save.
            payload=dict(identity=identity,step=completed,tokens=completed*32768,
                model=model.state_dict(),optimizer=opt.state_dict(),
                aux_optimizer=adam.state_dict(),counters=opt.counters(),
                rng_cpu=torch.get_rng_state(),rng_cuda=cpu_tree(torch.cuda.get_rng_state_all()),
                rng_numpy=np.random.get_state(),rng_python=random.getstate(),
                validation_history=history,val_loss=last_val,totals=totals.copy(),
                runtime=dict(microbatch=micro,orth_dtype=orth_dtype),config=cfg,
                data_state=dict(step=completed,fingerprint=corpus.meta['fingerprint']),
                code_sha256=code_hashes,model_config=dataclasses.asdict(config))
            if not all(torch.isfinite(t).all().item() for t in payload['model'].values() if t.is_floating_point()):
                raise NumericalFailure('Nonfinite model; checkpoint not committed')
            saved=manager.save(payload);del payload
            if completed in keep_steps:manager.keep(saved)
            totals['checkpoint_seconds']+=time.perf_counter()-begin
        @torch.no_grad()
        def evaluate():
            status('validating');begin=time.perf_counter();model.eval();losses=[]
            for starts in corpus.valstarts:
                raw=np.array(corpus.val[starts[:,None]+corpus.offsets],dtype=np.int64)
                packed=torch.from_numpy(raw).pin_memory().to('cuda',non_blocking=True)
                for lo in range(0,8,min(micro,8)):
                    part=packed[lo:lo+min(micro,8)]
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        _,loss=model(part[:,:-1].contiguous(),part[:,1:].contiguous())
                    losses.append(loss.float()*len(part)/8)
            value=(torch.stack(losses).sum()/25).item();model.train()
            if not math.isfinite(value):raise NumericalFailure('Nonfinite validation loss')
            totals['validation_seconds']+=time.perf_counter()-begin
            return value
        if completed==0:
            last_val=evaluate();history.append(dict(step=0,tokens=0,val_loss=last_val))
            manager.save_best_weights(model,0,last_val);save()
        if completed>=cfg['steps']:
            # Recover a crash between last checkpoint, best-file publication and summary.
            try:
                best_meta=json.loads((root/'best.json').read_text())
                if sha256(root/'best_weights.pt')!=best_meta['sha256']:raise ValueError('best checksum')
            except (OSError,ValueError,KeyError):
                last_val=evaluate();manager.save_best_weights(model,completed,last_val)
            finalize();return
        torch.cuda.reset_peak_memory_stats()
        with (root/'metrics.jsonl').open('a',encoding='utf-8') as log, \
             (root/'matrix_metrics.jsonl').open('a',encoding='utf-8') as matrix_log:
            while completed<cfg['steps']:
                state_step=completed;status('training')
                data_start=time.perf_counter();packed=corpus.batch(completed)
                totals['data_wait_seconds']+=time.perf_counter()-data_start
                before=opt.counters()
                torch.cuda.synchronize();begin=time.perf_counter()
                model.zero_grad(set_to_none=True)
                loss_sum=torch.zeros((),device='cuda')
                for lo in range(0,32,micro):
                    part=packed[lo:lo+micro]
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        _,loss=model(part[:,:-1].contiguous(),part[:,1:].contiguous())
                        scaled=loss*(micro/32)
                    scaled.backward();loss_sum+=scaled.detach()
                found_inf.zero_()
                torch._amp_foreach_non_finite_check_and_unscale_(
                    [p.grad for p in trainable if p.grad is not None],found_inf,inverse_scale)
                if found_inf.item()!=0 or not math.isfinite(loss_sum.item()):
                    raise NumericalFailure('Nonfinite loss or gradients; optimizer not advanced')
                factor=lr_factor(completed,cfg.get('schedule_steps',cfg['steps']))
                for group in opt.param_groups:group['lr']=.001*factor
                for group in adam.param_groups:group['lr']=.002*factor
                opt_start,muon_end,opt_end=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
                opt_start.record()
                opt.step();muon_end.record();adam.step()
                opt_end.record();torch.cuda.synchronize()
                seconds=time.perf_counter()-begin
                completed+=1;state_step=completed
                totals['training_seconds']+=seconds
                # Everything below is outside step_seconds; the GPU is already synchronized.
                stats=cache_stats(before,opt.counters())
                muon_ms=opt_start.elapsed_time(muon_end);adamw_ms=muon_end.elapsed_time(opt_end)
                totals['muon_seconds']+=muon_ms/1000;totals['adamw_seconds']+=adamw_ms/1000
                rows=opt.matrix_log();step_times={}
                add_times(step_times,rows);add_times(totals['matrix_times'],rows)
                nonfinite=sum(r['residual_status'] in ('nan','inf') for r in rows)
                totals['nonfinite_residuals']+=nonfinite
                row=dict(step=completed,tokens=completed*32768,loss=loss_sum.item(),
                    step_seconds=seconds,optimizer_interval_ms=opt_start.elapsed_time(opt_end),
                    muon_ms=muon_ms,adamw_ms=adamw_ms,matrix_times=summarize_times(step_times),
                    step_nonfinite_residuals=nonfinite,
                    attempt=attempt,lr_factor=factor,microbatch=micro,
                    orth_dtype=orth_dtype,total_training_seconds=totals['training_seconds'],
                    total_wall_seconds=wall_seconds(),**stats,**opt.counters())
                log.write(json.dumps(row)+'\n');log.flush()
                matrix_log.write(json.dumps(dict(step=completed,attempt=attempt,**matrix_columns(rows)),
                                            separators=(',',':'))+'\n');matrix_log.flush()
                if completed%cfg.get('eval_every',100)==0 or completed==cfg['steps']:
                    last_val=evaluate();history.append(dict(step=completed,tokens=completed*32768,val_loss=last_val))
                    manager.save_best_weights(model,completed,last_val)
                    atomic_json(root/'validation.json',history)
                    print(f'{cfg["name"]} step={completed}/{cfg["steps"]} loss={row["loss"]:.5f} val={last_val:.5f} '
                          f'seconds={seconds:.3f} hit_rate={percent(stats["hit_rate"])} '
                          f'overall={percent(stats["cumulative_hit_rate"])} {time_summary()}',flush=True)
                elif completed%10==0:
                    print(f'{cfg["name"]} step={completed}/{cfg["steps"]} loss={row["loss"]:.5f} seconds={seconds:.3f} '
                          f'hit_rate={percent(stats["hit_rate"])} {time_summary()}',flush=True)
                stopped=(Path(cfg['study_root'])/'STOP').exists()
                smoke_stop=args.max_steps is not None and completed>=args.max_steps
                timed_stop=args.max_attempt_seconds and time.time()-start_wall>=args.max_attempt_seconds
                if completed%cfg.get('checkpoint_every',50)==0 or completed in keep_steps or completed==cfg['steps'] or stopped or smoke_stop or timed_stop:
                    save();os.fsync(log.fileno());os.fsync(matrix_log.fileno())
                if stopped or smoke_stop or timed_stop:
                    print(f'{cfg["name"]} stopped at step {completed}: {time_summary()}',flush=True)
                    status('paused' if stopped else 'smoke_checkpointed');return
        finalize()
    except torch.OutOfMemoryError:
        status('failed_oom');manager.event('oom_rollback_required',microbatch=micro)
        traceback.print_exc();raise SystemExit(42)
    except NumericalFailure as exc:
        status('failed_numerical',reason=str(exc));manager.event('numerical_rollback_required',reason=str(exc))
        traceback.print_exc();raise SystemExit(43)
    except Exception as exc:
        status('failed',reason=str(exc));manager.event('attempt_failed',reason=str(exc))
        traceback.print_exc();raise

if __name__=='__main__':main()
