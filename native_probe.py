"""Native CUDA residual/decision fusion via PyTorch's bundled NVRTC.

No toolkit installation, compilation subprocess, or third-party binary is used.
The candidate Gram GEMM remains cuBLAS; subtraction, squaring, reduction and
thresholding are fused into two small CUDA kernels. Eager fallback is explicit.
"""
import ctypes as C
import os
from pathlib import Path
import torch

SOURCE=r'''
extern "C" __global__ void residual_partial(const void* gram, float* partial,
                                             int n, int matrices, int dtype) {
    int matrix=blockIdx.x, part=blockIdx.y, lane=threadIdx.x;
    float accum=0.0f;
    int size=n*n;
    for(int j=part*blockDim.x+lane;j<size;j+=gridDim.y*blockDim.x) {
        int index=matrix*size+j;
        float value;
        if(dtype==0) value=((const float*)gram)[index];
        else if(dtype==1) {
            union {unsigned int bits;float value;} v;
            v.bits=((unsigned int)((const unsigned short*)gram)[index])<<16;
            value=v.value;
        } else {
            unsigned short h=((const unsigned short*)gram)[index];
            asm("cvt.f32.f16 %0, %1;":"=f"(value):"h"(h));
        }
        float delta=value-((j/n==j%n)?1.0f:0.0f);
        accum+=delta*delta;
    }
    __shared__ float work[256];work[lane]=accum;__syncthreads();
    for(int stride=128;stride;stride/=2) {
        if(lane<stride)work[lane]+=work[lane+stride];__syncthreads();
    }
    if(lane==0)partial[matrix*gridDim.y+part]=work[0];
}
extern "C" __global__ void residual_finish(const float* partial, float* errors,
                                            unsigned char* accepted,int n,
                                            int parts,int offset,float gamma) {
    int matrix=blockIdx.x,lane=threadIdx.x;
    __shared__ float work[256];
    work[lane]=(lane<parts)?partial[matrix*parts+lane]:0.0f;__syncthreads();
    for(int stride=128;stride;stride/=2) {
        if(lane<stride)work[lane]+=work[lane+stride];__syncthreads();
    }
    if(lane==0) {
        float scaled=work[0]/((float)n),error;
        asm("sqrt.rn.f32 %0, %1;":"=f"(error):"f"(scaled));
        errors[offset+matrix]=error;
        accepted[offset+matrix]=(gamma>=0.0f && error<=gamma && error<=3.402823466e+38f);
    }
}
'''

class NativeProbe:
    def __init__(self):
        torch.cuda.init()
        # lazy CUDA init alone does not establish a current driver context.
        self.context_anchor=torch.empty(1,device='cuda')
        torch.cuda.current_stream()
        self.library_dir=Path(torch.__file__).parent/'lib'
        if os.name=='nt':
            self.search=os.add_dll_directory(str(self.library_dir))
            paths=list(self.library_dir.glob('nvrtc64*.dll'))
        else:
            import ctypes.util
            paths=list(self.library_dir.glob('libnvrtc.so*'))
            for package_root in [Path(torch.__file__).parent.parent,Path('/usr/local/cuda')]:
                for relative in ['nvidia/cuda_nvrtc/lib','lib64','targets/x86_64-linux/lib']:
                    paths.extend((package_root/relative).glob('libnvrtc.so*'))
            if not paths:
                located=ctypes.util.find_library('nvrtc')
                if located:paths=[located]
        if not paths:raise RuntimeError('No available NVRTC shared library')
        self.nvrtc=C.CDLL(str(paths[0]))
        self.driver=C.WinDLL('nvcuda.dll') if os.name=='nt' else C.CDLL('libcuda.so.1')
        self._setup()
        program=C.c_void_p()
        self.check(self.nvrtc.nvrtcCreateProgram(C.byref(program),SOURCE.encode(),
                    b'cachemuon_probe.cu',0,None,None),'create program')
        options=(C.c_char_p*2)(b'--gpu-architecture=compute_80',b'--std=c++11')
        code=self.nvrtc.nvrtcCompileProgram(program,2,options)
        logsize=C.c_size_t();self.nvrtc.nvrtcGetProgramLogSize(program,C.byref(logsize))
        log=C.create_string_buffer(logsize.value);self.nvrtc.nvrtcGetProgramLog(program,log)
        if code:raise RuntimeError(f'NVRTC compile failed {code}: {log.value.decode()}')
        size=C.c_size_t();self.check(self.nvrtc.nvrtcGetPTXSize(program,C.byref(size)),'PTX size')
        self.ptx=C.create_string_buffer(size.value)
        self.check(self.nvrtc.nvrtcGetPTX(program,self.ptx),'PTX')
        self.nvrtc.nvrtcDestroyProgram(C.byref(program))
        self.module=C.c_void_p()
        self.check(self.driver.cuModuleLoadDataEx(C.byref(self.module),self.ptx,0,None,None),'module load')
        self.functions={}
        for name in ['residual_partial','residual_finish']:
            f=C.c_void_p();self.check(self.driver.cuModuleGetFunction(C.byref(f),self.module,name.encode()),name)
            self.functions[name]=f
        self.compile_log=log.value.decode()

    def _setup(self):
        self.nvrtc.nvrtcCreateProgram.argtypes=[C.POINTER(C.c_void_p),C.c_char_p,C.c_char_p,C.c_int,C.c_void_p,C.c_void_p]
        self.nvrtc.nvrtcCompileProgram.argtypes=[C.c_void_p,C.c_int,C.POINTER(C.c_char_p)]
        for method in ['nvrtcGetProgramLogSize','nvrtcGetPTXSize']:
            getattr(self.nvrtc,method).argtypes=[C.c_void_p,C.POINTER(C.c_size_t)]
        for method in ['nvrtcGetProgramLog','nvrtcGetPTX']:
            getattr(self.nvrtc,method).argtypes=[C.c_void_p,C.c_void_p]
        self.nvrtc.nvrtcDestroyProgram.argtypes=[C.POINTER(C.c_void_p)]
        self.driver.cuModuleLoadDataEx.argtypes=[C.POINTER(C.c_void_p),C.c_void_p,C.c_uint,C.c_void_p,C.c_void_p]
        self.driver.cuModuleGetFunction.argtypes=[C.POINTER(C.c_void_p),C.c_void_p,C.c_char_p]
        self.driver.cuLaunchKernel.argtypes=[C.c_void_p,C.c_uint,C.c_uint,C.c_uint,
            C.c_uint,C.c_uint,C.c_uint,C.c_uint,C.c_void_p,C.POINTER(C.c_void_p),C.c_void_p]

    @staticmethod
    def check(code,operation):
        if code:raise RuntimeError(f'{operation} failed: CUDA/NVRTC status {code}')

    def launch(self,name,grid,values):
        parameters=(C.c_void_p*len(values))(*[C.cast(C.pointer(v),C.c_void_p) for v in values])
        self.check(self.driver.cuLaunchKernel(self.functions[name],*grid,256,1,1,0,
            C.c_void_p(torch.cuda.current_stream().cuda_stream),parameters,None),name)

    def residual(self,gram,errors,accepted,offset,gamma):
        assert gram.is_contiguous() and gram.ndim==3
        matrices,n,_=gram.shape
        dtype={torch.float32:0,torch.bfloat16:1,torch.float16:2}[gram.dtype]
        partial=torch.empty((matrices,32),device=gram.device,dtype=torch.float32)
        self.launch('residual_partial',(matrices,32,1),[
            C.c_void_p(gram.data_ptr()),C.c_void_p(partial.data_ptr()),
            C.c_int(n),C.c_int(matrices),C.c_int(dtype)])
        self.launch('residual_finish',(matrices,1,1),[
            C.c_void_p(partial.data_ptr()),C.c_void_p(errors.data_ptr()),
            C.c_void_p(accepted.data_ptr()),C.c_int(n),C.c_int(32),C.c_int(offset),C.c_float(gamma)])
        # Eager allocator lifetime follows the current stream, including our launches.
        return partial

_INSTANCE=None
def get_probe():
    global _INSTANCE
    if _INSTANCE is None:_INSTANCE=NativeProbe()
    return _INSTANCE

if __name__=='__main__':
    import json
    rows=[]
    for dtype in [torch.float32,torch.bfloat16,torch.float16]:
        torch.manual_seed(55)
        x=torch.randn(12,128,256,device='cuda',dtype=dtype)/16
        gram=(x@x.mT).contiguous()
        err=torch.empty(12,device='cuda');flags=torch.empty(12,device='cuda',dtype=torch.uint8)
        get_probe().residual(gram,err,flags,0,.8)
        ref=(gram.float()-torch.eye(128,device='cuda')).norm(dim=(-2,-1))/(128**.5)
        error=float((err-ref).abs().max())
        assert torch.allclose(err,ref,atol=2e-6,rtol=2e-6)
        assert torch.equal(flags.bool(),ref<=.8)
        rows.append(dict(dtype=str(dtype),max_absolute_error=error,decisions_equal=True))
    Path('results/native_probe_validation.json').write_text(json.dumps(dict(passed=True,cases=rows),indent=2))
    print(rows)
