"""Crash-consistent two-slot checkpoints with verified rollback and best selection.

A slot is committed only after payload flush/fsync, atomic rename, checksum and
atomic sidecar publication. The other slot is never touched during that commit.
Readers reject incomplete or corrupt slots, validate identity and choose by step.
"""
import hashlib, json, os, shutil, time
from pathlib import Path
import torch

def process_stamp(pid):
    if os.name!='nt':
        try:
            # Linux /proc start ticks distinguish a live process from PID reuse.
            fields=Path(f'/proc/{int(pid)}/stat').read_text().rsplit(')',1)[1].split()
            return int(fields[19])
        except (OSError,ValueError,IndexError):return None
    import ctypes as C
    from ctypes import wintypes as W
    kernel=C.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[C.c_uint,C.c_int,C.c_uint];kernel.OpenProcess.restype=C.c_void_p
    kernel.GetProcessTimes.argtypes=[C.c_void_p,C.POINTER(W.FILETIME),C.POINTER(W.FILETIME),C.POINTER(W.FILETIME),C.POINTER(W.FILETIME)]
    kernel.CloseHandle.argtypes=[C.c_void_p]
    handle=kernel.OpenProcess(0x1000,False,int(pid))
    if not handle:return None
    created,exited,kernel_time,user_time=[W.FILETIME() for _ in range(4)]
    okay=kernel.GetProcessTimes(handle,*[C.byref(x) for x in [created,exited,kernel_time,user_time]])
    kernel.CloseHandle(handle)
    if not okay:return None
    return (created.dwHighDateTime<<32)|created.dwLowDateTime

class ProcessLock:
    """OS-owned lock: automatically released when a crash terminates its owner."""
    def __init__(self,path):
        self.file=Path(path).open('a+b')
        if self.file.tell()==0:self.file.write(b'0');self.file.flush()
        self.file.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.file.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.file.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            self.file.close();raise RuntimeError('Another live process holds this job lock')
        atomic_json(str(path)+'.owner.json',dict(pid=os.getpid(),created=process_stamp(os.getpid()),time=time.time()))

def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()

def durable_replace(source,target):
    # Windows readers/antivirus may briefly deny rename while holding a file.
    # Retry without discarding the old committed file or publishing a sidecar.
    for attempt in range(60):
        try:
            os.replace(source,target);return
        except PermissionError:
            if attempt==59:raise
            time.sleep(min(.02*(attempt+1),.25))

def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    durable_replace(tmp,path)

def cpu_tree(value,memo=None):
    """Copy state while retaining tied-weight aliases to avoid duplicate storage."""
    if memo is None:memo={}
    if isinstance(value,torch.Tensor):
        key=(str(value.device),value.data_ptr(),tuple(value.shape),tuple(value.stride()),str(value.dtype))
        if key not in memo:memo[key]=value.detach().cpu()
        return memo[key]
    if isinstance(value,dict):return {k:cpu_tree(v,memo) for k,v in value.items()}
    if isinstance(value,list):return [cpu_tree(v,memo) for v in value]
    if isinstance(value,tuple):return tuple(cpu_tree(v,memo) for v in value)
    return value

class Checkpoints:
    def __init__(self,root,identity):
        self.root=Path(root).resolve();self.root.mkdir(parents=True,exist_ok=True)
        self.identity=identity
        self.events=self.root/'recovery_events.jsonl'

    def event(self,kind,**details):
        with self.events.open('a',encoding='utf-8') as f:
            f.write(json.dumps(dict(time=time.time(),kind=kind,**details))+'\n')
            f.flush();os.fsync(f.fileno())

    def candidates(self):
        found=[]
        for slot in range(2):
            payload=self.root/f'slot{slot}.pt'
            sidecar=self.root/f'slot{slot}.json'
            try:
                m=json.loads(sidecar.read_text())
                if m['identity']!=self.identity:raise ValueError('identity mismatch')
                if not payload.is_file() or payload.stat().st_size!=m['bytes']:
                    raise ValueError('payload size mismatch')
                if sha256(payload)!=m['sha256']:raise ValueError('payload checksum mismatch')
                found.append((m['step'],payload,m))
            except (OSError,ValueError,KeyError) as exc:
                if payload.exists() or sidecar.exists():
                    self.event('checkpoint_rejected',slot=slot,reason=str(exc))
        return sorted(found,key=lambda row:row[0],reverse=True)

    def load(self,selection='latest'):
        candidates=self.candidates()
        if selection=='previous':candidates=candidates[1:]
        elif selection not in ('latest','auto'):
            requested=Path(selection).resolve()
            candidates=[row for row in candidates if row[1]==requested]
        for step,path,meta in candidates:
            try:
                # Only this project's own checksummed, identity-matched payloads.
                state=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
                if state['step']!=step or state['identity']!=self.identity:
                    raise ValueError('checkpoint content differs from sidecar')
                self.event('checkpoint_selected',step=step,path=str(path),selection=selection)
                return state,meta
            except Exception as exc:
                self.event('checkpoint_load_failed',path=str(path),reason=str(exc))
        return None,None

    def save(self,state):
        assert state['identity']==self.identity
        existing=self.candidates()
        # Overwrite the oldest slot while retaining the newest verified fallback.
        slot=0 if not existing else 1-int(existing[0][1].stem[-1])
        target=self.root/f'slot{slot}.pt';tmp=self.root/f'slot{slot}.pt.tmp'
        if tmp.exists():
            assert tmp.parent==self.root
            tmp.unlink() # uncommitted debris; two committed slots remain untouched
        free=shutil.disk_usage(self.root).free
        estimate=(existing[0][1].stat().st_size if existing else 1600*1024**2)
        if free < estimate+256*1024**2:
            # Reclaim only an old slot after verifying another full fallback.
            if existing and target.exists() and target!=existing[0][1]:
                assert target.parent==self.root
                target.unlink()
                self.event('old_slot_reclaimed_for_space',slot=slot)
        try:
            with tmp.open('wb') as f:
                torch.save(state,f);f.flush();os.fsync(f.fileno())
            checksum=sha256(tmp);size=tmp.stat().st_size
            # torch.save success is insufficient: reopen before publishing it.
            test=torch.load(tmp,map_location='cpu',weights_only=False,mmap=True)
            assert test['identity']==self.identity and test['step']==state['step']
            del test
            durable_replace(tmp,target)
            meta=dict(identity=self.identity,step=state['step'],tokens=state['tokens'],
                      sha256=checksum,bytes=size,time=time.time(),
                      val_loss=state.get('val_loss'),
                      validation_step=(state.get('validation_history') or [{}])[-1].get('step'))
            atomic_json(target.with_suffix('.json'),meta)
            atomic_json(self.root/'latest.json',dict(slot=slot,**meta))
            self.event('checkpoint_committed',step=state['step'],slot=slot,bytes=size)
            return meta
        except Exception as exc:
            self.event('checkpoint_save_failed',step=state['step'],reason=str(exc))
            raise

    def keep(self,meta):
        """Make a verified permanent copy of a committed slot. Slot saves never touch it."""
        folder=self.root/'permanent';folder.mkdir(exist_ok=True)
        target=folder/f'step_{meta["step"]:06d}.pt';sidecar=target.with_suffix('.json')
        try:
            kept=json.loads(sidecar.read_text())
            if (kept['identity']==self.identity and kept['sha256']==meta['sha256']
                    and sha256(target)==meta['sha256']):return target
        except (OSError,ValueError,KeyError):pass
        tmp=target.with_suffix('.pt.tmp')
        try:
            source=next((path for _,path,m in self.candidates() if m['sha256']==meta['sha256']),None)
            if source is None:raise RuntimeError('No valid slot to copy')
            with source.open('rb') as src,tmp.open('wb') as dst:
                shutil.copyfileobj(src,dst,8*1024*1024);dst.flush();os.fsync(dst.fileno())
            if sha256(tmp)!=meta['sha256']:raise RuntimeError('Permanent copy checksum differs')
            durable_replace(tmp,target);atomic_json(sidecar,meta)
        except Exception as exc:
            self.event('permanent_copy_failed',step=meta['step'],reason=str(exc))
            raise
        self.event('permanent_copy_committed',step=meta['step'],path=str(target))
        return target

    def save_best_weights(self,model,step,val_loss):
        meta_path=self.root/'best.json'
        try:previous=json.loads(meta_path.read_text())
        except (OSError,ValueError):previous=None
        target=self.root/'best_weights.pt';tmp=self.root/'best_weights.pt.tmp'
        if previous and previous['val_loss']<=val_loss:
            if target.exists() and target.stat().st_size==previous['bytes'] and sha256(target)==previous['sha256']:
                return False
            self.event('best_weights_integrity_fallback',step=step)
        with tmp.open('wb') as f:
            torch.save(dict(model=model.state_dict(),
                            step=step,val_loss=val_loss,identity=self.identity),f)
            f.flush();os.fsync(f.fileno())
        meta=dict(step=step,val_loss=val_loss,sha256=sha256(tmp),bytes=tmp.stat().st_size,
                  identity=self.identity)
        durable_replace(tmp,target);atomic_json(meta_path,meta)
        return True
