"""Deterministic disk-bounded sample across the full 9B-token OWT source.

Retains ~2 GB for the 1B-token study, rather than downloading the 18 GB source.
Each round has 32 independent uniformly selected source blocks. Each block's
32 nonoverlapping length-1024 windows are randomly permuted across 32 updates.
This is a documented block-shuffle sampling deviation from fully IID windows.
"""
import argparse, concurrent.futures, hashlib, json, os, shutil, subprocess, time
from pathlib import Path
import numpy as np
from checkpointing import atomic_json,ProcessLock,durable_replace

REPO='alexkstern/owt-gpt2bpe-9B'
REVISION='83e92a4ee6b760eba605a1410b2b373fab89883a'
SOURCE_TOKENS=9015870208
BLOCK_TOKENS=32769

def fetch(split,start,length):
    end=start+length-1
    url=f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{split}.bin?download=true&range_start={start}'
    cmd=['curl.exe' if os.name=='nt' else 'curl','-L','--fail','--silent','--show-error','--retry','6',
         '--retry-all-errors','--retry-delay','3','--max-time','120','--connect-timeout','20',
         '--max-filesize',str(length),'-r',f'{start}-{end}',
         '--write-out','\n__CURL_END__%{http_code}|%header{content-range}',url]
    for attempt in range(3):
        result=subprocess.run(cmd,capture_output=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if result.returncode==0:break
        if attempt<2:time.sleep(2**attempt)
    if result.returncode:
        raise RuntimeError(f'curl exit={result.returncode}, range={start}-{end}: '+result.stderr.decode(errors='replace')[-1000:])
    body,tail=result.stdout.rsplit(b'\n__CURL_END__',1)
    footer=tail.decode(errors='replace')
    # curl stdout can retain a partial failed response before a successful retry.
    # The last complete body precedes the final validated Content-Range footer.
    payload=body[-length:]
    if len(payload)!=length or not footer.startswith(f'206|bytes {start}-{end}/'):
        raise RuntimeError(f'Invalid ranged response: body_bytes={len(body)}, footer={footer[:200]!r}')
    arr=np.frombuffer(payload,dtype='<u2')
    if len(arr) and arr.max()>50256:raise RuntimeError('Invalid GPT-2 token IDs')
    return payload

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--steps',type=int,default=30520)
    ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--seed',type=int,default=20261031)
    ap.add_argument('--root',default='data/openwebtext')
    args=ap.parse_args();root=Path(args.root);root.mkdir(parents=True,exist_ok=True)
    lock=ProcessLock(root/'.preparation.lock')
    rounds=(args.steps+31)//32;count=rounds*32
    rng=np.random.default_rng(args.seed)
    indices=rng.integers(0,SOURCE_TOKENS//BLOCK_TOKENS,size=count,dtype=np.int64)
    perms=np.stack([rng.permutation(32).astype(np.uint8) for _ in range(count)]).reshape(rounds,32,32)
    plan=dict(repo=REPO,revision=REVISION,source_tokens=SOURCE_TOKENS,seed=args.seed,
              target_steps=args.steps,effective_batch=32,sequence_length=1024,
              block_tokens=BLOCK_TOKENS,blocks=count,rounds=rounds,
              train_sample_bytes=count*BLOCK_TOKENS*2,
              sampling='32 independent uniform source blocks/round; permuted nonoverlapping windows',
              source_train_lfs_sha256='7f2939befd4c531c191bd087e5e30dac19ef814459005aa13073374007544af9')
    fingerprint=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    plan['fingerprint']=fingerprint
    existing=root/'data_manifest.json'
    if existing.exists():
        old=json.loads(existing.read_text())
        if old['fingerprint']!=fingerprint:raise RuntimeError('Existing data plan has a different identity')
    else:atomic_json(existing,plan)
    val=root/'val.bin';val_bytes=2_000_000
    if not val.exists() or val.stat().st_size!=val_bytes:
        payload=fetch('val',0,val_bytes)
        with val.with_suffix('.tmp').open('wb') as f:f.write(payload);f.flush();os.fsync(f.fileno())
        durable_replace(val.with_suffix('.tmp'),val)
    plan.update(validation_tokens=val_bytes//2,
                validation_sha256=hashlib.sha256(val.read_bytes()).hexdigest())
    atomic_json(existing,plan)
    for filename,array in [('source_blocks.npy',indices),('window_permutations.npy',perms)]:
        path=root/filename
        try:matches=path.exists() and np.array_equal(np.load(path,allow_pickle=False),array)
        except (OSError,ValueError):matches=False
        if not matches:
            tmp=path.with_suffix('.tmp')
            with tmp.open('wb') as f:np.save(f,array);f.flush();os.fsync(f.fileno())
            durable_replace(tmp,path)
    plan.update(source_blocks_sha256=hashlib.sha256((root/'source_blocks.npy').read_bytes()).hexdigest(),
                permutations_sha256=hashlib.sha256((root/'window_permutations.npy').read_bytes()).hexdigest())
    atomic_json(existing,plan)
    progress_path=root/'download_progress.json'
    progress=json.loads(progress_path.read_text()) if progress_path.exists() else dict(completed=0,chunk_sha256=[])
    target=root/'train_sample.bin'
    if not target.exists():
        if shutil.disk_usage(root).free<plan['train_sample_bytes']+4*1024**3:
            raise RuntimeError('Insufficient free space for data plus crash-safe checkpoints')
        with target.open('wb') as f:f.truncate(plan['train_sample_bytes']);f.flush();os.fsync(f.fileno())
    assert target.stat().st_size==plan['train_sample_bytes']
    # Recheck the last committed download batch after a crash, before trusting it.
    with target.open('rb') as f:
        for i in range(max(0,progress['completed']-32),progress['completed']):
            f.seek(i*BLOCK_TOKENS*2);payload=f.read(BLOCK_TOKENS*2)
            if hashlib.sha256(payload).hexdigest()!=progress['chunk_sha256'][i]:
                progress['completed']=i;progress['chunk_sha256']=progress['chunk_sha256'][:i]
                atomic_json(progress_path,progress);break
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool,target.open('r+b') as f:
        for lo in range(progress['completed'],count,args.workers):
            selected=list(range(lo,min(count,lo+args.workers)))
            futures=[pool.submit(fetch,'train',int(indices[i])*BLOCK_TOKENS*2,BLOCK_TOKENS*2) for i in selected]
            for i,future in zip(selected,futures):
                payload=future.result();f.seek(i*BLOCK_TOKENS*2);f.write(payload)
                progress['chunk_sha256'].append(hashlib.sha256(payload).hexdigest())
            f.flush();os.fsync(f.fileno())
            progress['completed']=selected[-1]+1;progress['time']=time.time()
            atomic_json(progress_path,progress)
            if lo%max(1,32*args.workers)==0:
                print(f'DATA blocks={progress["completed"]}/{count} bytes={progress["completed"]*BLOCK_TOKENS*2}',flush=True)
    # Fixed disjoint heldout source; 25 batches of 8 sequences use 204800 tokens.
    if not val.exists() or val.stat().st_size!=val_bytes:
        # Limit one ranged download to ~2MB; it is independent from train.bin.
        payload=fetch('val',0,val_bytes)
        with val.with_suffix('.tmp').open('wb') as f:f.write(payload);f.flush();os.fsync(f.fileno())
        durable_replace(val.with_suffix('.tmp'),val)
    plan.update(complete=True,validation_tokens=val_bytes//2,
                validation_sha256=hashlib.sha256(val.read_bytes()).hexdigest(),
                completed_chunks=progress['completed'])
    atomic_json(existing,plan)
    print('OPENWEBTEXT DATA READY',json.dumps(plan),flush=True)

if __name__=='__main__':main()
