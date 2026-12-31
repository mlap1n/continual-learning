import unittest

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from block_lora import Bank, RoutedProjection, activate, patch


class TestFfnOnly(unittest.TestCase):
    def test_only_mlp_projections_in_each_block_are_adapted(self):
        torch.manual_seed(0)
        model = GPT2LMHeadModel(GPT2Config(n_layer=2,n_embd=12,n_head=3,
            n_positions=16,vocab_size=29)).eval().requires_grad_(False)
        ids = torch.tensor([[2,3,7]])
        attention = [(b.attn.c_attn,b.attn.c_proj) for b in model.transformer.h]
        head = model.lm_head
        expected = model(ids,use_cache=False).logits
        sizes = patch(model,rematerialize=True)
        self.assertEqual(len(sizes),4,"Only two FFN projections per block can be adapted")
        for i,b in enumerate(model.transformer.h):
            self.assertIs(b.attn.c_attn,attention[i][0])
            self.assertIs(b.attn.c_proj,attention[i][1])
            self.assertIsInstance(b.mlp.c_fc,RoutedProjection)
            self.assertIsInstance(b.mlp.c_proj,RoutedProjection)
        self.assertIs(model.lm_head,head)
        bank = Bank(sizes,[2]*6,model.device)
        with activate(((bank.adapters[5],False),(bank.adapters[1],True))):
            actual = model(ids,use_cache=False).logits
        torch.testing.assert_close(actual,expected)
        actual.square().sum().backward()
        self.assertTrue(all(a.up.weight.grad is not None for a in bank.adapters[1]))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertTrue(all(p.grad is None for p in bank.adapters[5].parameters()))


if __name__ == "__main__":
    unittest.main()
