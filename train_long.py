"""Checkpointed paper-scale GPT-2 Small/OpenWebText training on native CUDA."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse, dataclasses, hashlib, json, math, random, time, traceback
from pathlib import Path
import numpy as np
import torch
from checkpointing import Checkpoints,atomic_json,cpu_tree,ProcessLock,sha256,durable_replace,process_stamp
from model import GPT,GPTConfig
from stable_optim import StudyMuon,work_dtype

class NumericalFailure(RuntimeError):pass

def lr_factor(step,steps):
    fraction=step/steps
    return 1. if fraction<=.4 else max(.05,1.-.95*(fraction-.4)/.6)

class Corpus:
    def __init__(self,root,steps):
        self.root=Path(root)
        self.meta=json.loads((self.root/'data_manifest.json').read_text())
        if steps>self.meta['target_steps']:raise ValueError('Training exceeds data-plan target')
        for name,key in [('source_blocks.npy','source_blocks_sha256'),('window_permutations.npy','permutations_sha256')]:
            if key in self.meta and sha256(self.root/name)!=self.meta[key]:
                raise RuntimeError(f'Data-plan integrity failure: {name}')
        self.tokens=np.memmap(self.root/'train_sample.bin',dtype='<u2',mode='r')
        self.perms=np.load(self.root/'window_permutations.npy',mmap_mode='r')
        if sha256(self.root/'val.bin')!=self.meta['validation_sha256']:
            from prepare_openwebtext import fetch
            replacement=fetch('val',0,2_000_000)
            tmp=self.root/'val.repair.tmp'
            with tmp.open('wb') as f:f.write(replacement);f.flush();os.fsync(f.fileno())
            if sha256(tmp)!=self.meta['validation_sha256']:raise RuntimeError('Validation repair checksum differs')
            durable_replace(tmp,self.root/'val.bin')
        self.val=np.memmap(self.root/'val.bin',dtype='<u2',mode='r')
        self.sources=np.load(self.root/'source_blocks.npy',mmap_mode='r')
        self.verified_rounds=set()
        self.offsets=np.arange(1025,dtype=np.int64)
        vg=np.random.default_rng(778)
        self.valstarts=vg.integers(0,len(self.val)-1025,size=(25,8))
        self.wait_seconds=0.

    def batch(self,step,status):
        round_index,position=divmod(step,32)
        required=(round_index+1)*32
        start=time.perf_counter()
        while True:
            try:complete=json.loads((self.root/'download_progress.json').read_text())['completed']
            except (OSError,ValueError):complete=0
            if complete>=required:break
            status('data_wait',required_blocks=required,completed_blocks=complete)
            time.sleep(5)
        self.wait_seconds+=time.perf_counter()-start
        if round_index not in self.verified_rounds:
            progress=json.loads((self.root/'download_progress.json').read_text())
            for block_id in range(round_index*32,required):
                lo=block_id*32769
                if hashlib.sha256(self.tokens[lo:lo+32769].tobytes()).hexdigest()!=progress['chunk_sha256'][block_id]:
                    status('repairing_data',block=block_id)
                    from prepare_openwebtext import fetch
                    replacement=fetch('train',int(self.sources[block_id])*32769*2,32769*2)
                    if hashlib.sha256(replacement).hexdigest()!=progress['chunk_sha256'][block_id]:
                        raise RuntimeError('Pinned-source data repair differs from committed checksum')
                    with (self.root/'train_sample.bin').open('r+b') as f:
                        f.seek(lo*2);f.write(replacement);f.flush();os.fsync(f.fileno())
                    with (self.root/'data_repairs.jsonl').open('a') as f:
                        f.write(json.dumps(dict(time=time.time(),block=block_id))+'\n');f.flush();os.fsync(f.fileno())
            self.verified_rounds.add(round_index)
        block=(round_index*32+np.arange(32,dtype=np.int64))*32769
        starts=block+self.perms[round_index,:,position].astype(np.int64)*1024
        data=np.array(self.tokens[starts[:,None]+self.offsets],dtype=np.int64)
        return torch.from_numpy(data).pin_memory().to('cuda',non_blocking=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',required=True)
    ap.add_argument('--microbatch',type=int)
    ap.add_argument('--precision',choices=['mixed','bf16','fp16','fp32'])
    ap.add_argument('--backend',choices=['naive','async'])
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
    precision=args.precision or cfg.get('precision','mixed')
    backend=args.backend or cfg.get('backend','naive')
    attempt=f'{os.getpid()}-{int(time.time())}'
    created=process_stamp(os.getpid())
    code_hashes={name:sha256(Path(__file__).parent/name) for name in
                 ['train_long.py','stable_optim.py','native_probe.py','checkpointing.py']}
    state_step=0;last_val=None;start_wall=time.time()
    def status(state,**extra):
        atomic_json(root/'status.json',dict(state=state,pid=os.getpid(),attempt=attempt,
            step=state_step,target_steps=cfg['steps'],tokens=state_step*32768,process_created=created,
            target_tokens=cfg['steps']*32768,time=time.time(),microbatch=micro,
            precision=precision,backend=backend,last_val_loss=last_val,**extra))
    try:
        if (Path(cfg.get('study_root','study'))/'STOP').exists():
            # A paused project must not initialize CUDA or take another update,
            # including when an older supervisor launches a late child.
            candidates=manager.candidates()
            if candidates:
                state_step=candidates[0][0];last_val=candidates[0][2].get('val_loss')
            status('paused');return
        status('initializing')
        assert torch.cuda.is_available(),'Native CUDA is required'
        torch.set_num_threads(4)
        torch.cuda.set_per_process_memory_fraction(.85)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.manual_seed(cfg.get('seed',42));np.random.seed(cfg.get('seed',42));random.seed(cfg.get('seed',42))
        assert 32%micro==0 and 1<=micro<=8
        corpus=Corpus(cfg['data_dir'],cfg['steps'])
        if corpus.meta['fingerprint']!=cfg['data_fingerprint']:
            raise ValueError('Data identity differs from configured study')
        config=GPTConfig(block_size=1024,vocab_size=50257,n_layer=12,n_head=12,
                         n_embd=768,dropout=0.,bias=False)
        model=GPT(config).cuda()
        matrices=[p for n,p in model.named_parameters() if p.ndim==2 and '.h.' in n]
        mids={id(p) for p in matrices}
        auxiliary=[p for p in model.parameters() if id(p) not in mids]
        opt=StudyMuon(matrices,method=cfg['method'],gamma=cfg.get('gamma',5.),
            lr=.001,precision=precision,backend=backend,native=cfg.get('native_probe',True))
        adam=torch.optim.AdamW(auxiliary,lr=.002,betas=(.9,.999),weight_decay=1e-4,fused=True)
        if opt.native_error:manager.event('native_probe_eager_fallback',reason=opt.native_error)
        completed=0;history=[];totals=dict(training_seconds=0.,checkpoint_seconds=0.,validation_seconds=0.,data_wait_seconds=0.)
        loaded,meta=manager.load(args.resume)
        if loaded:
            model.load_state_dict(loaded['model']);opt.load_state_dict(loaded['optimizer'])
            adam.load_state_dict(loaded['aux_optimizer']);opt.restore_counters(loaded['counters'])
            for p,s in opt.state.items():
                if 'cache' in s:s['cache']=s['cache'].to(work_dtype(p.shape,precision))
            if loaded['runtime']['precision']!=precision:
                for state in opt.state.values():state.pop('cache',None)
                manager.event('precision_change_invalidated_caches',old=loaded['runtime']['precision'],new=precision)
            torch.set_rng_state(loaded['rng_cpu']);torch.cuda.set_rng_state_all(loaded['rng_cuda'])
            np.random.set_state(loaded['rng_numpy']);random.setstate(loaded['rng_python'])
            completed=loaded['step'];history=loaded['validation_history'];totals=loaded['totals']
            last_val=loaded.get('val_loss');state_step=completed
            manager.event('resume_runtime',microbatch=micro,precision=precision,backend=backend)
            del loaded
        elif any(root.glob('slot*.pt')):
            raise RuntimeError('Existing checkpoint files have no valid matching fallback; refusing silent restart')
        found_inf=torch.zeros((),device='cuda');inverse_scale=torch.ones((),device='cuda')
        trainable=list(model.parameters())
        def finalize():
            summary=dict(complete=True,identity=identity,config=cfg,step=completed,tokens=completed*32768,
                validation_history=history,final_val_loss=last_val,best=json.loads((root/'best.json').read_text()),
                counters=opt.counters(),totals=totals,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                precision=precision,backend=backend,native_probe=opt.native is not None,
                native_probe_error=opt.native_error,device=torch.cuda.get_device_name(),torch=torch.__version__,
                run_elapsed_seconds=time.time()-start_wall,code_sha256=code_hashes,
                model_config=dataclasses.asdict(config))
            atomic_json(root/'summary.json',summary);status('complete')
        def save():
            status('checkpointing')
            begin=time.perf_counter();torch.cuda.synchronize()
            # torch.save stages one CUDA storage at a time. Keeping GPU state
            # references avoids constructing a second 1+GB CPU snapshot and
            # preserves tied aliases; no optimizer work runs during this save.
            payload=dict(identity=identity,step=completed,tokens=completed*32768,
                model=model.state_dict(),optimizer=opt.state_dict(),
                aux_optimizer=adam.state_dict(),counters=opt.counters(),
                rng_cpu=torch.get_rng_state(),rng_cuda=cpu_tree(torch.cuda.get_rng_state_all()),
                rng_numpy=np.random.get_state(),rng_python=random.getstate(),
                validation_history=history,val_loss=last_val,totals=totals.copy(),
                runtime=dict(microbatch=micro,precision=precision,backend=backend),config=cfg,
                data_state=dict(step=completed,fingerprint=corpus.meta['fingerprint']),
                code_sha256=code_hashes,model_config=dataclasses.asdict(config))
            if not all(torch.isfinite(t).all().item() for t in payload['model'].values() if t.is_floating_point()):
                raise NumericalFailure('Nonfinite model; checkpoint not committed')
            manager.save(payload);del payload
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
        with (root/'metrics.jsonl').open('a',encoding='utf-8') as log:
            while completed<cfg['steps']:
                state_step=completed;status('training')
                packed=corpus.batch(completed,status)
                totals['data_wait_seconds']+=corpus.wait_seconds;corpus.wait_seconds=0.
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
                opt_start=torch.cuda.Event(enable_timing=True);opt_end=torch.cuda.Event(enable_timing=True)
                opt_start.record()
                if opt.begin():
                    adam.step() # Independent weights overlap asynchronous flag transfer.
                    opt.finish()
                else:opt.step();adam.step()
                opt_end.record();torch.cuda.synchronize()
                seconds=time.perf_counter()-begin
                completed+=1;state_step=completed
                totals['training_seconds']+=seconds
                row=dict(step=completed,tokens=completed*32768,loss=loss_sum.item(),
                    step_seconds=seconds,optimizer_interval_ms=opt_start.elapsed_time(opt_end),
                    attempt=attempt,lr_factor=factor,microbatch=micro,precision=precision,
                    backend=backend,**opt.counters())
                log.write(json.dumps(row)+'\n');log.flush()
                if completed%cfg.get('eval_every',100)==0 or completed==cfg['steps']:
                    last_val=evaluate();history.append(dict(step=completed,tokens=completed*32768,val_loss=last_val))
                    manager.save_best_weights(model,completed,last_val)
                    atomic_json(root/'validation.json',history)
                    print(f'{cfg["name"]} step={completed}/{cfg["steps"]} val={last_val:.5f} hits={opt.hits}/{opt.probes}',flush=True)
                elif completed%10==0:
                    print(f'{cfg["name"]} step={completed}/{cfg["steps"]} loss={row["loss"]:.5f} seconds={seconds:.3f}',flush=True)
                stopped=(Path(cfg.get('study_root','study'))/'STOP').exists()
                smoke_stop=args.max_steps is not None and completed>=args.max_steps
                timed_stop=args.max_attempt_seconds and time.time()-start_wall>=args.max_attempt_seconds
                if completed%cfg.get('checkpoint_every',50)==0 or completed==cfg['steps'] or stopped or smoke_stop or timed_stop:
                    save();os.fsync(log.fileno())
                if stopped or smoke_stop or timed_stop:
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
