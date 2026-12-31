"""Run in the pinned image on CPU with python -B tests/continual_model_checks.py."""

import hashlib
import unittest

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from swift_training.continual_model import (
    dream_cross_entropy, next_tokens, teacher_topk, update_ema, write_pool,
)


class ContinualModelChecks(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng():
            torch.manual_seed(27)
            self.model = GPT2LMHeadModel(GPT2Config(
                vocab_size=64, n_positions=32, n_embd=16, n_layer=1, n_head=2,
                bos_token_id=63, eos_token_id=63,
                attn_pdrop=0.0, resid_pdrop=0.0, embd_pdrop=0.0,
            )).eval()

    def test_next_token_alignment_uses_all_predictions(self):
        inputs, targets = next_tokens(torch.tensor([[21, 20, 10, 14], [1, 2, 3, 4]]))
        self.assertEqual(inputs.tolist(), [[21, 20, 10], [1, 2, 3]])
        self.assertEqual(targets.tolist(), [[20, 10, 14], [2, 3, 4]])

    @torch.no_grad()
    def test_kv_cache_matches_full_prefix(self):
        words = torch.tensor([[2, 8, 1, 3], [9, 8, 7, 6]])
        full = self.model(words, use_cache=False).logits
        first = self.model(words[:, :2], use_cache=True)
        tail = self.model(words[:, 2:], past_key_values=first.past_key_values, use_cache=True)
        torch.testing.assert_close(full[:, 2:], tail.logits, rtol=1e-4, atol=1e-6)

    def test_pool_hash_repeats_with_same_writer_and_seed(self):
        def sample(seed, cached=True):
            return write_pool(self.model, 6, window_tokens=5, burn_tokens=2, seed=seed,
                              use_cache=cached)

        first = sample(11)
        digest = lambda tensor: hashlib.sha256(bytes(tensor.flatten().tolist())).hexdigest()
        self.assertEqual(tuple(first.shape), (6, 5))
        self.assertEqual(digest(first), digest(sample(11)))
        self.assertEqual(digest(first), digest(sample(11, cached=False)))
        self.assertNotEqual(digest(first), digest(sample(12)))

    def test_live_and_precomputed_teacher_targets_agree(self):
        words = torch.tensor([[2, 8, 1, 3], [9, 8, 7, 6]])
        inputs, _ = next_tokens(words)
        p = self.model(inputs).logits.detach()
        live = p.softmax(-1).topk(32, dim=-1)
        cached = teacher_topk(self.model, words, 32)
        torch.testing.assert_close(cached.values, live.values)
        self.assertTrue(torch.equal(cached.indices, live.indices))
        student = p.flip(-1).requires_grad_()
        loss = dream_cross_entropy(student, cached.values, cached.indices)
        closer = dream_cross_entropy(student, live.values, live.indices)
        torch.testing.assert_close(loss, closer)
        # Independent target calculation for one position using explicit tail mass.
        q = student[0, 0].detach().softmax(-1)
        picked = cached.indices[0, 0]
        mask = torch.ones_like(q, dtype=torch.bool)
        mask[picked] = False
        expected = torch.zeros_like(q)
        expected[picked] = cached.values[0, 0]
        expected[mask] = q[mask] / q[mask].sum() * (1 - expected.sum())
        gradient, = torch.autograd.grad(loss, student)
        torch.testing.assert_close(gradient[0, 0] * 6, q - expected)

    @torch.no_grad()
    def test_ema_only_moves_after_a_successful_optimizer_step(self):
        teacher = torch.nn.Linear(1, 1, bias=False).requires_grad_(False)
        student = torch.nn.Linear(1, 1, bias=False)
        teacher.weight.zero_()
        student.weight.fill_(8)
        update_ema(teacher, student, tau=4, step_succeeded=False)
        self.assertEqual(teacher.weight.item(), 0)
        update_ema(teacher, student, tau=4, step_succeeded=True)
        self.assertEqual(teacher.weight.item(), 2)
        self.assertEqual(student.weight.item(), 8)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
