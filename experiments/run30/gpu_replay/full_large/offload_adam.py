"""Run native torch Adam on a second device using shared transfer buffers."""
import torch

class OffloadAdam:
    def __init__(self, parameters, device, historic=False, *, lr=None):
        self.items=[]
        params=list(parameters)
        largest=max(p.numel() for p in params)
        self.storage=torch.empty(largest,device=device,dtype=params[0].dtype)
        self.grads=torch.empty_like(self.storage)
        if lr is None: lr=3e-5 if historic else 2e-4
        cls=torch.optim.Adam if historic else torch.optim.AdamW
        for p in params:
            value=torch.nn.Parameter(self.storage[:p.numel()].view(p.shape))
            value.grad=self.grads[:p.numel()].view(p.shape)
            opt=cls([value],lr=lr,weight_decay=0.,foreach=False)
            self.items.append((p,value,opt))

    def zero_grad(self,set_to_none=True):
        assert set_to_none
        for p,_,_ in self.items: p.grad=None

    @torch.no_grad()
    def step(self):
        for p,value,opt in self.items:
            if p.grad is None: raise ValueError("Missing full-weight gradient")
            value.copy_(p)
            value.grad.copy_(p.grad)
            opt.step()
            p.copy_(value)

def verify():
    for historic in (True,False):
        g=torch.Generator().manual_seed(41)
        ref=[torch.nn.Parameter(torch.randn(*shape,generator=g)) for shape in ((6,3),(8,),(4,9))]
        test=[torch.nn.Parameter(p.detach().clone()) for p in ref]
        cls=torch.optim.Adam if historic else torch.optim.AdamW
        native=cls(ref,lr=3e-5 if historic else 2e-4,weight_decay=0.,foreach=False)
        staged=OffloadAdam(test,"cpu",historic)
        for _ in range(5):
            for a,b in zip(ref,test):
                grad=torch.randn(a.shape,generator=g)
                a.grad=grad;b.grad=grad.clone()
            native.step();staged.step()
            for a,b in zip(ref,test): torch.testing.assert_close(a,b,rtol=0,atol=0)
            native.zero_grad(set_to_none=True);staged.zero_grad()
        print("Exact independent Adam histories",historic,flush=True)

if __name__=="__main__": verify()
