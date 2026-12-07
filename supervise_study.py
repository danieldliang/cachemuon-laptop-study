"""Run the OpenWebText experiments one at a time on a Windows GPU.

On the study laptop, a logon task restarts the supervisor after a reboot.
OS locks prevent duplicate supervisors and trainers. Training resumes from
the last valid checkpoint.
"""
import ctypes,hashlib,json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
from checkpointing import ProcessLock,atomic_json,sha256,process_stamp

ROOT=Path(__file__).resolve().parent
STUDY=ROOT/'study'
NO_WINDOW=getattr(subprocess,'CREATE_NO_WINDOW',0)

def running(pid,created=None):
    if not pid:return False
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[ctypes.c_uint,ctypes.c_int,ctypes.c_uint]
    kernel.OpenProcess.restype=ctypes.c_void_p
    kernel.GetExitCodeProcess.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_uint)]
    kernel.CloseHandle.argtypes=[ctypes.c_void_p]
    handle=kernel.OpenProcess(0x1000,False,int(pid))
    if not handle:return False
    code=ctypes.c_uint();kernel.GetExitCodeProcess(handle,ctypes.byref(code));kernel.CloseHandle(handle)
    return code.value==259 and (created is None or process_stamp(pid)==created)

def read(path,default=None):
    try:return json.loads(Path(path).read_text())
    except (OSError,ValueError):return default

def valid_best(root):
    meta=read(root/'best.json')
    path=root/'best_weights.pt'
    return bool(meta and path.exists() and path.stat().st_size==meta['bytes'] and sha256(path)==meta['sha256'])

def prune_completed(plan,required_free=4*1024**3):
    """Reclaim only reproducible optimizer slots from COMPLETED, verified runs."""
    for config_path in plan['runs']:
        cfg=read(config_path);root=Path(cfg['run_dir']).resolve()
        if shutil.disk_usage(STUDY).free>=required_free:return
        summary=read(root/'summary.json')
        if not summary or not summary.get('complete') or not valid_best(root):continue
        assert STUDY.resolve() in root.parents
        removed=[]
        for name in ['slot0.pt','slot1.pt']:
            path=root/name
            if path.exists():
                assert path.parent==root;path.unlink();removed.append(name)
        if removed:
            atomic_json(root/'retention.json',dict(completed=True,best_weights_retained=True,
                optimizer_slots_pruned=removed,reason='disk budget; completed run will not be retrained',time=time.time()))

def main():
    os.chdir(ROOT);STUDY.mkdir(exist_ok=True)
    try:lock=ProcessLock(STUDY/'.supervisor.lock')
    except RuntimeError:return
    log=(STUDY/'supervisor.log').open('a',encoding='utf-8',buffering=1)
    sys.stdout=log;sys.stderr=log
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001) # process-scoped idle-sleep inhibition
    plan=read(STUDY/'study_plan.json')
    if not plan:raise RuntimeError('Missing study_plan.json')
    if read(STUDY/'resource_policy.json',{}).get('paused_all_by_user'):
        atomic_json(STUDY/'status.json',dict(state='paused_by_user',pid=os.getpid(),time=time.time()))
        return
    def status(state,**extra):
        atomic_json(STUDY/'status.json',dict(state=state,pid=os.getpid(),time=time.time(),**extra))
    def event(kind,**extra):
        with (STUDY/'events.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(dict(kind=kind,time=time.time(),**extra))+'\n');f.flush();os.fsync(f.fileno())
    prep=None;prep_log=None;last_telemetry=0.
    def telemetry():
        nonlocal last_telemetry
        if time.time()-last_telemetry<300:return
        last_telemetry=time.time()
        try:
            data=subprocess.run(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used,temperature.gpu,power.draw,clocks.current.sm',
                '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=15,creationflags=NO_WINDOW)
            with (STUDY/'hardware_telemetry.csv').open('a',encoding='utf-8') as f:f.write(data.stdout)
        except Exception as exc:event('telemetry_unavailable',reason=str(exc))
    def ensure_preparation():
        nonlocal prep,prep_log
        meta=read(ROOT/'data/openwebtext/data_manifest.json',{})
        if meta.get('complete'):return
        if prep is not None and prep.poll() is None:return
        owner=read(ROOT/'data/openwebtext/.preparation.lock.owner.json',{})
        if running(owner.get('pid'),owner.get('created')):return
        prep_log=(STUDY/'data_preparation.log').open('a',encoding='utf-8')
        prep=subprocess.Popen([sys.executable,'-u','prepare_openwebtext.py','--steps','30520','--workers','6'],
            cwd=ROOT,stdout=prep_log,stderr=subprocess.STDOUT,creationflags=NO_WINDOW)
        event('preparation_started',pid=prep.pid)
    def stop_preparation():
        if prep is not None and prep.poll() is None:
            prep.terminate();event('preparation_paused',pid=prep.pid)
    # Idempotent agent-maintenance job: checkpoint/pause, run one isolated GPU
    # ablation, then resume. A human STOP marker is never cleared here.
    maintenance=read(STUDY/'maintenance.json',{})
    stop=STUDY/'STOP'
    if maintenance and stop.exists() and stop.read_text()==maintenance.get('stop_marker'):
        for config_path in plan['runs']:
            cfg=read(config_path);prior=read(Path(cfg['run_dir'])/'status.json',{})
            while running(prior.get('pid'),prior.get('process_created')):time.sleep(2)
        result=ROOT/'results/speculative_ablation.json'
        valid=result.exists() and result.stat().st_mtime>=maintenance['requested_time'] and read(result,{}).get('correctness_passed')
        if not valid:
            status('maintenance_ablation')
            with (STUDY/'speculative_ablation.log').open('a',encoding='utf-8') as output:
                code=subprocess.call([sys.executable,'-u','speculative_ablation.py'],cwd=ROOT,
                    stdout=output,stderr=subprocess.STDOUT,creationflags=NO_WINDOW)
            if code:status('maintenance_failed',exit_code=code);return
        maintenance.update(complete=True,completed_time=time.time())
        atomic_json(STUDY/'maintenance.json',maintenance)
        if stop.exists() and stop.read_text()==maintenance['stop_marker']:stop.unlink()
        event('maintenance_completed',kind_name='speculative_ablation')
    status('starting')
    for config_path in plan['runs']:
        cfg=read(config_path);run=Path(cfg['run_dir'])
        summary=read(run/'summary.json')
        if summary and summary.get('complete') and valid_best(run):continue
        retries=0
        runtime=read(run/'runtime_override.json',{})
        micro=runtime.get('microbatch',cfg.get('microbatch',4))
        precision=runtime.get('precision',cfg['precision'])
        backend=runtime.get('backend',cfg['backend'])
        while True:
            # A remote result may be published while this loop is waiting.
            if read(run/'summary.json',{}).get('complete') and valid_best(run):break
            if (STUDY/'STOP').exists():
                stop_preparation();status('paused_by_stop_file',run=cfg['name']);return
            assignment=read(STUDY/'remote_assignments.json',{}).get(cfg['name'],{})
            if assignment.get('active'):
                summary=read(run/'summary.json',{})
                if summary.get('complete') and valid_best(run):break
                status('awaiting_external_run',run=cfg['name'],provider=assignment.get('provider'))
                time.sleep(30);continue
            ensure_preparation()
            meta=read(ROOT/'data/openwebtext/data_manifest.json',{})
            progress=read(ROOT/'data/openwebtext/download_progress.json',{})
            if progress.get('completed',0)<32 or not meta.get('validation_sha256'):
                status('preparing_data',completed_blocks=progress.get('completed',0),run=cfg['name'])
                time.sleep(10);continue
            prior=read(run/'status.json',{})
            if prior.get('pid')!=os.getpid() and running(prior.get('pid'),prior.get('process_created')):
                # A child can outlive its supervisor; adopt it rather than start a second GPU job.
                status('adopting_existing_training',run=cfg['name'],child_pid=prior['pid'])
                while running(prior['pid'],prior.get('process_created')):
                    ensure_preparation();telemetry()
                    live=read(run/'status.json',{})
                    if live.get('pid')==prior['pid'] and time.time()-live.get('time',0)>1800:
                        event('stalled_adopted_child_terminated',run=cfg['name'],pid=prior['pid'])
                        import signal
                        os.kill(prior['pid'],signal.SIGTERM);break
                    time.sleep(10)
                if read(run/'summary.json',{}).get('complete') and valid_best(run):break
                if (STUDY/'STOP').exists():
                    stop_preparation();status('paused_by_stop_file',run=cfg['name']);return
            prune_completed(plan)
            run.mkdir(parents=True,exist_ok=True)
            cmd=[sys.executable,'-u','train_long.py','--config',str(config_path),
                 '--microbatch',str(micro),'--precision',precision,'--backend',backend]
            status('training',run=cfg['name'],microbatch=micro,precision=precision,backend=backend)
            event('training_attempt_started',run=cfg['name'],command=cmd)
            with (run/'console.log').open('a',encoding='utf-8') as output:
                process=subprocess.Popen(cmd,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,
                                         creationflags=NO_WINDOW)
                while process.poll() is None:
                    ensure_preparation()
                    telemetry()
                    live=read(run/'status.json',{})
                    if live.get('pid')==process.pid and time.time()-live.get('time',0)>1800:
                        event('stalled_child_terminated',run=cfg['name'],pid=process.pid)
                        process.terminate();break
                    time.sleep(10)
                code=process.wait()
            event('training_attempt_exited',run=cfg['name'],code=code)
            if read(run/'summary.json',{}).get('complete') and valid_best(run):break
            if (STUDY/'STOP').exists():stop_preparation();status('paused_by_stop_file',run=cfg['name']);return
            retries+=1
            if code==42 and micro>1:
                micro//=2;event('oom_microbatch_fallback',run=cfg['name'],microbatch=micro,
                    effective_batch=32,token_schedule_unchanged=True)
            elif code==43 and precision!='fp32':
                precision='fp32';event('numerical_fp32_fallback',run=cfg['name'])
            elif code==46:
                time.sleep(30);continue
            elif code and backend=='async' and 'illegal memory' in (run/'console.log').read_text(errors='replace')[-5000:].lower():
                backend='naive';event('kernel_eager_fallback',run=cfg['name'])
            atomic_json(run/'runtime_override.json',dict(microbatch=micro,precision=precision,
                backend=backend,retries=retries,time=time.time()))
            delay=min(600,30*2**min(retries-1,5))
            status('recovering',run=cfg['name'],exit_code=code,retry_in_seconds=delay)
            time.sleep(delay)
        event('training_run_complete',run=cfg['name'])
    status('generating_final_report')
    with (STUDY/'finalization.log').open('a',encoding='utf-8') as output:
        code=subprocess.call([sys.executable,'finalize_study.py'],cwd=ROOT,stdout=output,
                             stderr=subprocess.STDOUT,creationflags=NO_WINDOW)
    if code:status('finalization_needs_repair',exit_code=code)
    else:status('ready_for_report_review',report=str(ROOT.parent/'cachemuon_completed_study.pdf'))
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)

if __name__=='__main__':
    while True:
        try:main();break
        except Exception:
            STUDY.mkdir(exist_ok=True)
            with (STUDY/'fatal.log').open('a',encoding='utf-8') as f:
                f.write(traceback.format_exc()+'\n');f.flush();os.fsync(f.fileno())
            time.sleep(60)
