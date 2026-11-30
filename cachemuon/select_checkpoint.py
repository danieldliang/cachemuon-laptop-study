"""Select newest valid full resume state or checksummed best evaluation weights."""
import argparse,json
from pathlib import Path
import torch
from cachemuon.checkpointing import Checkpoints,sha256

def select(root,purpose='resume',selection='latest'):
    if purpose=='resume' and selection=='best':
        raise ValueError('Best evaluation weights lack full optimizer state; use latest or previous for exact resume')
    root=Path(root);cfg=json.loads((root/'config.json').read_text())
    import hashlib
    identity=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    manager=Checkpoints(root,identity)
    if purpose=='evaluate' and selection=='best':
        try:
            meta=json.loads((root/'best.json').read_text());path=root/'best_weights.pt'
            assert meta['identity']==identity and path.stat().st_size==meta['bytes']
            assert sha256(path)==meta['sha256']
            state=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
            assert state['identity']==identity
            return dict(path=str(path.resolve()),step=state['step'],val_loss=state['val_loss'],
                        selection='best_validated',purpose=purpose,fallback=False)
        except (OSError,ValueError,KeyError,AssertionError) as exc:
            manager.event('best_weights_rejected',reason=str(exc))
    candidates=manager.candidates()
    if selection=='previous':candidates=candidates[1:]
    for step,path,meta in candidates:
        return dict(path=str(path.resolve()),step=step,
                    val_loss=meta.get('val_loss') if meta.get('validation_step')==step else None,
                    last_validation_step=meta.get('validation_step'),last_validation_loss=meta.get('val_loss'),
                    selection='latest_valid_full_state',purpose=purpose,
                    fallback=(selection=='best'))
    raise RuntimeError('No valid checkpoint; refusing unverified or silent scratch recovery')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True)
    ap.add_argument('--purpose',choices=['resume','evaluate'],default='resume')
    ap.add_argument('--selection',choices=['latest','previous','best'],default='latest')
    args=ap.parse_args();print(json.dumps(select(args.run,args.purpose,args.selection),indent=2))
