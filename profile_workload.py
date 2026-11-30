"""Short native-CUDA workload for external Nsight Systems capture."""
import torch
from stable_optim import StudyMuon
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
for backend in ['naive','async']:
    torch.manual_seed(5)
    params=[torch.nn.Parameter(torch.randn(768,768,device='cuda')) for _ in range(4)]
    for p in params:p.grad=torch.randn_like(p)
    opt=StudyMuon(params,'cache',gamma=5,backend=backend)
    for _ in range(3):opt.step()
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push('cachemuon_'+backend)
    for _ in range(5):opt.step()
    torch.cuda.nvtx.range_pop();torch.cuda.synchronize()
    print(backend,opt.counters(),flush=True)
