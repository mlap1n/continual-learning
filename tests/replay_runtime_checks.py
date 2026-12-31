"""Run in the offline GPT-2 image with the data-only reference archive."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import unittest

import torch
from transformers import GPT2Config, GPT2Model

import replay_runtime as runtime
from historical_day1 import historical_day1


class ReplayTests(unittest.TestCase):
    def test_schedule(self):
        ref = Path("/reference/run30_gpt2medium")
        cfg = json.loads((ref / "settings30.json").read_bytes())["A"]
        data = torch.load(ref / "data30_gpt2-medium_T256.pt", weights_only=True, mmap=True)
        checks = json.loads(Path("medium/clean/clean-input-hashes.json").read_bytes())
        for day in range(1, 39):
            rows = runtime.night_windows(data, cfg, day)
            self.assertEqual(sha256(rows.numpy().tobytes()).hexdigest(), checks[str(day + 38)])
        for seed in (0, 1):
            for replay, arm in [(False, "finetune_nodream"), (True, "finetune_free")]:
                plan = historical_day1(arm, seed)
                rng = torch.Generator().manual_seed((seed + 1) * 1000003 + 7919)
                order = torch.randperm(cfg["day"], generator=rng)
                self.assertEqual(order[:32].tolist(), list(plan.held_out))
                actual = [("dream" if k == "rem" else k, tuple(ids.tolist()))
                          for k, ids in runtime.updates(order[32:], cfg, replay, rng)]
                expected = [(e.kind, e.indices) for e in plan.events if e.kind in ("text", "dream")]
                self.assertEqual(len(actual), 388 if replay else 114)
                self.assertEqual(actual, expected)

    def test_top_tokens_and_tail(self):
        logp = torch.tensor([0.1, 0.2, 0.3, 0.4]).log().requires_grad_()
        q = runtime.dream_target(logp, (torch.tensor([0.5, 0.2]), torch.tensor([1, 3])))
        self.assertFalse(q.requires_grad)
        torch.testing.assert_close(q, torch.tensor([0.075, 0.5, 0.225, 0.2]))

    def test_teacher_and_updates(self):
        torch.manual_seed(4)
        cfg = dict(day=10, ref=2, batch=4, passes=2, rem=2, pool=8, hold=3,
                   dream_len=6, burn=2, vocab=41, gen_chunk=4, clip=1.0, targets="top32",
                   admit=2, schedule_of=[None, "code"], kind_of=[None, "new"])
        model = GPT2Model(GPT2Config(n_layer=1, n_embd=12, n_head=2, vocab_size=41)).eval()
        original = runtime.Expert(model.requires_grad_(False), frozen=True)
        rows = torch.randint(0, 41, (10, 9))
        tables = runtime.unigram_tables({"code": rows}, 41)

        @torch.no_grad()
        def token_lp(expert, x, batch):
            logits, _ = expert.logits(x[:, :-1])
            return logits.log_softmax(-1).gather(-1, x[:, 1:, None]).squeeze(-1)

        def stats(teacher, pool, batch):
            return {"surprisal": -token_lp(teacher, pool, batch).mean(1)}

        def learn(expert, x, size, clip, teacher=None, mode="text"):
            expert.opt.zero_grad()
            logits, _ = expert.logits(x[:, :-1])
            if mode == "text":
                loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten())
            else:
                ref, _ = teacher.logits(x[:, :-1])
                target = runtime.dream_target(logits.log_softmax(-1), ref.softmax(-1).topk(32))
                loss = -(target * logits.log_softmax(-1)).sum(-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(expert.params(), clip)
            expert.opt.step()

        # Compare cached generation with recomputing the full prefix.
        generated = runtime.write_dreams(original, 4, 7, 2, 41, torch.Generator().manual_seed(7), 4)
        rng = torch.Generator().manual_seed(7)
        tokens = torch.randint(41, (4, 1), generator=rng)
        for _ in range(8):
            logits, _ = original.logits(tokens)
            sample = torch.multinomial(logits[:, -1].softmax(-1), 1, generator=rng)
            tokens = torch.cat((tokens, sample), dim=1)
        self.assertTrue(torch.equal(generated, tokens[:, 2:]))

        for replay in (False, True):
            learner = runtime.Expert(deepcopy(model).requires_grad_(True))
            learner.opt = torch.optim.Adam(learner.params(), lr=1e-3)
            record = runtime.train_day(
                learner, original, original, runtime.Store(8), runtime.Store(8, fifo=True),
                cfg, rows, 1, replay, tables, token_lp=token_lp, write=runtime.write_dreams,
                stats=stats, learn=learn,
            )
            self.assertEqual(record["text_batches"], 4)
            self.assertEqual(record["dream_batches"], 4 if replay else 0)
            self.assertEqual(record["rem_batches"], 2 if replay else 0)
            self.assertEqual(learner.nights, 1)
            single, _, kl, _ = runtime.evaluate(
                learner, original, {"val": {"code": rows}}, cfg, rows, token_lp
            )
            self.assertAlmostEqual(single["code"]["ce"], -token_lp(learner, rows, 4).mean().item())
            p = original.logits(rows[:, :-1])[0].log_softmax(-1)
            q = learner.logits(rows[:, :-1])[0].log_softmax(-1)
            self.assertAlmostEqual(kl, ((p - q) * p.exp()).sum(-1).mean().item(), places=6)
            self.assertGreater(kl, 0)


if __name__ == "__main__":
    unittest.main()
