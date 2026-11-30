"""Actual corruption/interrupted-write tests; uses tiny real optimizer states."""
import json
from pathlib import Path
import torch
from checkpointing import Checkpoints

def main():
    root=(Path(__file__).resolve().parent/'work/recovery_test')
    root.mkdir(parents=True,exist_ok=True)
    # Test directory is unique per execution, preserving prior evidence.
    import time
    root=root/str(time.time_ns())
    manager=Checkpoints(root,'test-config')
    torch.manual_seed(7)
    model=torch.nn.Linear(4,4)
    opt=torch.optim.AdamW(model.parameters(),lr=.01)
    inputs=torch.randn(3,4)
    def step():
        opt.zero_grad();loss=model(inputs).square().mean();loss.backward();opt.step()
    def state(i):
        return dict(identity='test-config',step=i,tokens=i*12,model=model.state_dict(),
                    opt=opt.state_dict(),rng=torch.get_rng_state())
    step();manager.save(state(1));step();manager.save(state(2))
    expected={k:v.clone() for k,v in model.state_dict().items()}
    step();uninterrupted={k:v.clone() for k,v in model.state_dict().items()}
    loaded,_=manager.load()
    model.load_state_dict(loaded['model']);opt.load_state_dict(loaded['opt'])
    torch.set_rng_state(loaded['rng']);step()
    assert all(torch.equal(v,uninterrupted[k]) for k,v in model.state_dict().items())
    # Simulate an OS crash while a newer temporary payload is incomplete.
    (root/'slot0.pt.tmp').write_bytes(b'incomplete')
    assert manager.load()[0]['step']==2
    newest=manager.candidates()[0][1]
    with newest.open('r+b') as f:f.seek(100);f.write(b'CORRUPTED')
    fallback,_=manager.load()
    assert fallback['step']==1
    assert Checkpoints(root,'wrong-config').load()[0] is None
    # Best checkpoint selection is distinct from exact optimizer resumption.
    import hashlib
    from select_checkpoint import select
    select_root=root/'selection';select_root.mkdir()
    cfg=dict(test='best-selection')
    (select_root/'config.json').write_text(json.dumps(cfg))
    identity=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    selector=Checkpoints(select_root,identity)
    for i in [1,2]:
        selector.save(dict(identity=identity,step=i,tokens=i*12,model=model.state_dict(),val_loss=3.-i,
                           validation_history=[dict(step=i)]))
    selector.save_best_weights(model,1,2.)
    selector.save_best_weights(model,2,1.)
    selector.save_best_weights(model,3,1.5)
    assert select(select_root,'evaluate','best')['step']==2
    assert select(select_root,'resume','previous')['step']==1
    with (select_root/'best_weights.pt').open('r+b') as f:f.truncate(32)
    selected=select(select_root,'evaluate','best')
    assert selected['fallback'] and selected['step']==2
    payload=dict(passed=True,exact_optimizer_resume=True,incomplete_temp_ignored=True,
                 corrupt_latest_falls_back_to_previous=True,wrong_identity_rejected=True,
                 best_validation_model_selected=True,corrupt_best_falls_back_to_full_state=True,
                 evidence_directory=str(root))
    Path('results/recovery_validation.json').write_text(json.dumps(payload,indent=2))
    print(json.dumps(payload,indent=2))

if __name__=='__main__':main()
