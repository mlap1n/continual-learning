import importlib.util
import unittest
import torch
from torch import nn
from fixed_core import Adapter

class TestBlockLoRA(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("block_lora"),"Block LoRA unavailable")
        self.block=importlib.import_module("block_lora")
        torch.manual_seed(7)
        self.base=nn.Linear(3,5).requires_grad_(False)
        self.proj=self.block.RoutedProjection(self.base,0)
        self.shared=nn.ModuleList([Adapter(3,5,2)])
        self.special=nn.ModuleList([Adapter(3,5,2)])
        for adapter in (self.shared[0],self.special[0]):
            nn.init.normal_(adapter.up.weight)

    def test_selects_both_and_frozen_adapter_propagates_input_gradient(self):
        x=torch.randn(2,3,requires_grad=True)
        with self.block.activate(((self.shared,False),(self.special,True))):
            y=self.proj(x)
        desired=self.base(x)+self.shared[0](x)+self.special[0](x)
        torch.testing.assert_close(y,desired)
        dx=torch.autograd.grad(desired.sum(),x)[0]
        y.sum().backward()
        torch.testing.assert_close(x.grad,dx)
        self.assertIsNone(self.shared[0].up.weight.grad)
        self.assertIsNotNone(self.special[0].up.weight.grad)
        self.assertIsNone(self.base.weight.grad)

    def test_backward_recomputation_retains_original_route(self):
        x=torch.randn(2,3,requires_grad=True)
        fn=self.block.checkpointed_forward(self.proj.forward)
        with self.block.activate(((self.special,True),)):
            y=fn(x)
        with self.block.activate(((self.shared,True),)):
            y.square().sum().backward()
        self.assertIsNotNone(self.special[0].down.weight.grad)
        self.assertIsNone(self.shared[0].down.weight.grad)

if __name__=="__main__":
    unittest.main()
