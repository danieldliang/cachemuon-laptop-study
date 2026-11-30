"""Verify direct CUDA-state checkpoint IO, aliases, replay and slot rotation."""
import json,time
from pathlib import Path
import torch
from checkpointing import Checkpoints,sha256

def main():
    assert torch.cuda.is_available()
    project=Path(__file__).resolve().parent
    evidence=project.parents[1]/'work'/('cuda_serialization_'+str(time.time_ns()))
    manager=Checkpoints(evidence,'cuda-serialization-regression')
    torch.manual_seed(37);torch.cuda.manual_seed_all(37)
    model=torch.nn.Linear(32,32).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    def step():
        opt.zero_grad(set_to_none=True)
        loss=model(torch.randn(8,32,device='cuda')).square().mean()
        loss.backward();opt.step();return float(loss)
    def payload(i):
        return dict(identity=manager.identity,step=i,tokens=i*8,model=model.state_dict(),
                    alias=model.weight,opt=opt.state_dict(),rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all())
    step();manager.save(payload(1));step();manager.save(payload(2))
    best_expected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    manager.save_best_weights(model,2,1.)
    expected_loss=step()
    expected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    loaded,_=manager.load()
    assert loaded['step']==2 and loaded['model']['weight'].device.type=='cpu'
    assert loaded['alias'].data_ptr()==loaded['model']['weight'].data_ptr()
    model.load_state_dict(loaded['model']);opt.load_state_dict(loaded['opt'])
    torch.set_rng_state(loaded['rng']);torch.cuda.set_rng_state_all(loaded['cuda_rng'])
    replay_loss=step()
    assert replay_loss==expected_loss
    assert all(torch.equal(v.detach().cpu(),expected[k]) for k,v in model.state_dict().items())
    # Rotate both slots while the old mmap-loaded payload still exists.
    manager.save(payload(3));step();manager.save(payload(4))
    assert manager.load()[0]['step']==4
    best=torch.load(evidence/'best_weights.pt',map_location='cpu',weights_only=False)
    assert all(torch.equal(v,best_expected[k]) for k,v in best['model'].items())
    metadata=json.loads((evidence/'best.json').read_text())
    assert metadata['sha256']==sha256(evidence/'best_weights.pt')
    report=dict(passed=True,direct_cuda_state_saved=True,cuda_optimizer_rng_replay_bitwise_equal=True,
                tensor_alias_preserved=True,both_slots_rotated_with_old_mmap_alive=True,
                best_weights_verified=True,gpu=torch.cuda.get_device_name(),evidence_directory=str(evidence))
    (project/'results/cuda_serialization_validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
