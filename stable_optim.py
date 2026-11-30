"""Fused recurrence, guarded precision and asynchronous amortized cache gates.

The paper-shaped BF16 mode is available explicitly. Engineering mode promotes
square Gram recurrences to FP32; this deviation is recorded in every run.
All optimizer variants use the same solver/precision within a comparison.
"""
import math
import torch
from optimizers import GRAM_COEFFS, POLAR_COEFFS, STANDARD_COEFFS, costs

def work_dtype(shape,precision):
    if precision=='mixed':return torch.float32 if shape[0]==shape[1] else torch.bfloat16
    return {'bf16':torch.bfloat16,'fp16':torch.float16,'fp32':torch.float32}[precision]

def normalized(m,dtype):
    # Reduce/normalize FP32 momentum before casting, preserving small magnitudes.
    x=m.T if m.shape[0]>m.shape[1] else m
    return (x/(x.norm()+1e-7)).to(dtype)

def direct(x,coefficients):
    for a,b,c in coefficients:
        r=x@x.T
        z=torch.addmm(r,r,r,beta=b,alpha=c)
        x=torch.addmm(x,z,x,beta=a)
    return x

def fresh(x,return_transform=False):
    r=x@x.T;eye=torch.eye(x.shape[0],dtype=x.dtype,device=x.device)
    q=eye;total=None
    for k,(a,b,c) in enumerate(GRAM_COEFFS,1):
        if k==2:
            x=q@x
            if return_transform:total=q
            r=x@x.T;q=eye
        z=torch.addmm(r,r,r,beta=b,alpha=c)
        q=torch.addmm(q,q,z,beta=a)
        if k<5 and k+1!=2:
            rz=torch.addmm(r,r,z,beta=a)
            r=torch.addmm(rz,z,rz,beta=a)
    out=q@x
    if return_transform:total=q@total
    return out,total

def residual(candidate):
    n=candidate.shape[0]
    gram=candidate@candidate.T
    return (gram.float()-torch.eye(n,device=candidate.device)).norm()/math.sqrt(n)

class StudyMuon(torch.optim.Optimizer):
    def __init__(self,params,method='gram',gamma=5.,lr=.001,momentum=.95,
                 weight_decay=1e-4,precision='mixed',backend='naive',native=True):
        super().__init__(params,dict(lr=lr,momentum=momentum,weight_decay=weight_decay))
        self.method,self.gamma,self.precision,self.backend=method,gamma,precision,backend
        self.hits=self.probes=self.calls=self.flops=self.host_gate_waits=0
        self.near_threshold_fallbacks=0
        self.native=None;self.native_error=None
        if native and method=='cache' and backend=='async':
            try:
                from native_probe import get_probe
                self.native=get_probe()
            except Exception as exc:self.native_error=str(exc)
        if backend=='async':
            self.copy_stream=torch.cuda.Stream()
            self.ready=torch.cuda.Event()
        self.pending=None

    def counters(self):
        return {k:getattr(self,k) for k in ['hits','probes','calls','flops','host_gate_waits',
                                           'near_threshold_fallbacks']}
    def restore_counters(self,values):
        for k,v in values.items():setattr(self,k,v)

    def _input(self,p,group):
        s=self.state[p]
        if 'momentum' not in s:s['momentum']=torch.zeros_like(p)
        s['momentum'].lerp_(p.grad,1-group['momentum'])
        return normalized(s['momentum'],work_dtype(p.shape,self.precision))

    def _update(self,p,out,group):
        if p.shape[0]>p.shape[1]:out=out.T
        p.add_(out,alpha=-group['lr'])

    @torch.no_grad()
    def begin(self):
        """Issue all probes, enqueue nonblocking D2H flags, return for independent work."""
        if self.backend!='async' or self.method!='cache':return False
        entries=[];grouped={};initial=[]
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:continue
                x=self._input(p,group);s=self.state[p]
                if 'cache' not in s:initial.append((p,x,group));continue
                key=(tuple(x.shape),x.dtype)
                grouped.setdefault(key,[]).append((p,x,group))
        count=sum(map(len,grouped.values()))
        errors=torch.empty(count,device='cuda',dtype=torch.float32)
        flags=torch.empty(count,device='cuda',dtype=torch.uint8)
        scratch=[];offset=0
        for (shape,dtype),items in grouped.items():
            xs=torch.stack([item[1] for item in items])
            qs=torch.stack([self.state[item[0]]['cache'] for item in items])
            candidates=qs@xs
            gram=(candidates@candidates.mT).contiguous()
            if self.native:
                scratch.append(self.native.residual(gram,errors,flags,offset,self.gamma))
            else:
                n=shape[0]
                e=(gram.float()-torch.eye(n,device='cuda')).norm(dim=(-2,-1))/math.sqrt(n)
                errors[offset:offset+len(items)].copy_(e)
                flags[offset:offset+len(items)].copy_((e<=self.gamma)&torch.isfinite(e))
            for i,(p,x,group) in enumerate(items):
                entries.append((p,x,candidates[i],group,offset+i))
            offset+=len(items)
        host_flags=torch.empty(count,dtype=torch.uint8,pin_memory=True)
        host_errors=torch.empty(count,dtype=torch.float32,pin_memory=True)
        self.copy_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.copy_stream):
            host_flags.copy_(flags,non_blocking=True)
            host_errors.copy_(errors,non_blocking=True)
            self.ready.record()
        flags.record_stream(self.copy_stream);errors.record_stream(self.copy_stream)
        # Parameter decay is independent of the decision and overlaps the copy.
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None:p.mul_(1-group['lr']*group['weight_decay'])
        self.pending=(entries,initial,host_flags,host_errors,scratch,flags,errors)
        return True

    @torch.no_grad()
    def finish(self):
        entries,initial,host_flags,host_errors,scratch,flags,errors=self.pending
        if len(entries):
            self.ready.synchronize();self.host_gate_waits+=1
        for p,x,candidate,group,index in entries:
            hit=bool(host_flags[index])
            # Preserve the reference decision in the rare floating-point boundary band.
            if abs(float(host_errors[index])-self.gamma)<1e-5*max(1.,abs(self.gamma)):
                hit=bool((residual(candidate)<=self.gamma).item())
                self.near_threshold_fallbacks+=1
            if hit:out=candidate
            else:out,self.state[p]['cache']=fresh(x,True)
            self.hits+=int(hit);self.probes+=1;self.calls+=1
            self.flops+=costs(p.shape)['hit' if hit else 'miss']
            self._update(p,out,group)
        for p,x,group in initial:
            out,self.state[p]['cache']=fresh(x,True)
            self.calls+=1;self.flops+=costs(p.shape)['fresh'];self._update(p,out,group)
        self.pending=None

    @torch.no_grad()
    def step(self):
        if self.backend=='async' and self.method=='cache':
            self.begin();self.finish();return
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:continue
                x=self._input(p,group);s=self.state[p];c=costs(p.shape)
                if self.method=='cache':
                    if 'cache' in s:
                        candidate=s['cache']@x
                        hit=bool((residual(candidate)<=self.gamma).item())
                        self.host_gate_waits+=1;self.probes+=1;self.hits+=int(hit)
                        if hit:out=candidate
                        else:out,s['cache']=fresh(x,True)
                        self.flops+=c['hit' if hit else 'miss']
                    else:
                        out,s['cache']=fresh(x,True);self.flops+=c['fresh']
                elif self.method=='gram':out,_=fresh(x);self.flops+=c['gram']
                else:
                    out=direct(x,STANDARD_COEFFS if self.method=='standard' else POLAR_COEFFS)
                    self.flops+=c['standard']
                p.mul_(1-group['lr']*group['weight_decay']);self._update(p,out,group)
                self.calls+=1
