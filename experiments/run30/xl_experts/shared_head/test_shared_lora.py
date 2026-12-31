import importlib.util
import unittest

import torch
from torch import nn
from adaptive_router import AdaptiveRouter
from fixed_core import LoRAHead, PREFIX

class SharedLoRATest(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.find_spec("shared_lora")
        self.assertIsNotNone(spec,"Shared LoRA is missing")
        self.shared = importlib.import_module("shared_lora")
        torch.manual_seed(29)
        self.head = LoRAHead(nn.Linear(4,9), [2]*6)
        for adapter in self.head.adapters:
            nn.init.normal_(adapter.up.weight, std=.1)
        self.h = torch.randn(3, PREFIX+7, 4)
        self.router = AdaptiveRouter(5,4,36)
        self.router.regression.copy_(torch.randn_like(self.router.regression)*.1)

    def test_domain_update_freezes_shared(self):
        result = self.shared.domain_logits(self.head, self.h, 2)
        expected = self.head.base(self.h)+self.head.adapters[-1](self.h)+self.head.adapters[2](self.h)
        torch.testing.assert_close(result, expected)
        result.square().mean().backward()
        self.assertIsNone(self.head.adapters[-1].up.weight.grad)
        self.assertIsNotNone(self.head.adapters[2].up.weight.grad)

    def test_base_update_uses_full_causal_mix_and_only_shared_gradient(self):
        got = self.shared.base_dream_logp(self.head,self.router,self.h)
        rank,weight=self.router.choose(self.h[:,:PREFIX].mean(1),2)
        common=self.head.base(self.h)+self.head.adapters[-1](self.h)
        for i in range(len(self.h)):
            prob=0.
            for j,w in zip(rank[i],weight[i]):
                delta=self.head.adapters[j](self.h[i,PREFIX-1:])
                prob=prob+float(w.exp())*(common[i,PREFIX-1:]+delta).softmax(-1)
            want=torch.cat((common[i,:PREFIX-1].log_softmax(-1),prob.log()))
            torch.testing.assert_close(got[i],want)
        loss=-got[...,0].mean()
        loss.backward()
        self.assertGreater(float(self.head.adapters[-1].up.weight.grad.norm()),0.)
        self.assertTrue(all(p.grad is None for a in self.head.adapters[:-1] for p in a.parameters()))
        self.assertTrue(all(p.grad is None for p in self.head.base.parameters()))

    def test_teacher_snapshot_combines_both_frozen_adapters(self):
        snapshot=self.shared.domain_snapshot(self.head,3)
        expected=self.head.adapters[3](self.h)+self.head.adapters[-1](self.h)
        torch.testing.assert_close(snapshot(self.h),expected)
        self.assertTrue(all(not p.requires_grad for p in snapshot.parameters()))
        with torch.no_grad():
            self.head.adapters[-1].up.weight.add_(1)
        torch.testing.assert_close(snapshot(self.h),expected)

if __name__ == "__main__":
    unittest.main()
