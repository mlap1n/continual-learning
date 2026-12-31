import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
import torch.nn.functional as F
from torch import nn

from dreams import distill, draw, per_dream, schedule, teacher_targets
from evaluate import DIRECTIONS, divergence, load_results, summarize
from experts import SelectiveProjection, select
from train import lessons, restore, save_checkpoint, text_order
from download import verify
from prepare import window_digest


class TestGranite(unittest.TestCase):
    def test_source_corruption(self):
        import hashlib
        with TemporaryDirectory() as directory:
            p = Path(directory) / "source"
            p.write_bytes(b"valid")
            digest = hashlib.sha256(b"valid").hexdigest()
            verify(p, digest)
            p.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify(p, digest)

    def test_digest_checks_window_order_and_layout(self):
        ids = torch.arange(514).reshape(2, 257)
        splits = {"nl": [[1, 0], [2, 0]]}
        original = window_digest({"nl": ids}, splits)
        self.assertNotEqual(original, window_digest({"nl": ids.flip(0)}, splits))
        for bad in (ids.int(), ids[:, :-1], ids[:1]):
            with self.assertRaises(ValueError):
                window_digest({"nl": bad}, splits)
        with self.assertRaises(ValueError):
            window_digest({"de": ids}, splits)

    def test_select_shared(self):
        nl = torch.tensor([[0.7, 0.3, 0.0], [0.7, 0.2, 0.1]])
        de = torch.tensor([[0.1, 0.3, 0.6], [0.8, 0.2, 0.0]])
        self.assertEqual(select(nl, de), [1, 0])

    def test_only_selected_slice_changes(self):
        packed = nn.Module()
        packed.weight = nn.Parameter(torch.ones(3, 4, 8))
        proj = SelectiveProjection(packed, 1)
        opt = torch.optim.Adam(proj.parameters(), lr=1e-3)
        x = torch.ones(5, 8, requires_grad=True)
        before = proj(x, [0, 3, 2])
        self.assertTrue(torch.equal(before, F.linear(x, packed.weight[0])))
        before.sum().backward()
        opt.step()
        after = proj(x, [0, 3, 2])
        self.assertFalse(torch.equal(before[:3], after[:3]))
        self.assertTrue(torch.equal(before[3:], after[3:]))
        self.assertTrue((x.grad > 0).all())
        self.assertTrue((packed.weight == 1).all())
        self.assertEqual(list(opt.state), [proj.selected])

    def test_kl_with_tail(self):
        teacher = torch.tensor([[0.5, 0.25, 0.15, 0.1]])
        ids, probs = teacher_targets(teacher.log(), 2)
        x = torch.tensor([[0.4, 0.3, 0.2, 0.1]]).log().requires_grad_()
        loss = distill(x, ids, probs)
        expected = F.kl_div(
            torch.tensor([0.4, 0.3, 0.3]).log(), torch.tensor([0.5, 0.25, 0.25]), reduction="sum"
        )
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertLess(abs(distill(teacher.log(), ids, probs).item()), 1e-6)

    def test_small_tail_survives_roundoff(self):
        x = torch.tensor([[32.0, 0.0, 0.0, 0.0]], requires_grad=True)
        ids = torch.tensor([[0, 1]])
        p = torch.tensor([[0.6, 0.1, 0.3]])
        loss = distill(x, ids, p)
        reference = F.kl_div(
            torch.tensor([[32.0, 0.0, 0.69314718]]).log_softmax(-1), p, reduction="sum"
        )
        torch.testing.assert_close(loss, reference)
        torch.testing.assert_close(
            torch.autograd.grad(loss, x)[0], torch.tensor([[0.4, -0.1, -0.15, -0.15]])
        )
        _, probs = teacher_targets(x.detach(), 2)
        self.assertGreater(probs[0, -1].item(), 0)
        with self.assertRaises(ValueError):
            distill(x, ids, p[:, :-1])

    def test_close_distributions(self):
        gen = torch.Generator().manual_seed(7)
        logits = torch.randn(256, 4096, generator=gen) * 5
        ids, p = teacher_targets(logits)
        errors = torch.stack([distill(a, b, c) for a, b, c in zip(logits, ids, p, strict=True)])
        self.assertTrue((errors >= 0).all())
        self.assertLess(float(errors.max()), 1e-12)
        # A small real difference must survive the roundoff correction.
        student = logits.clone()
        student.scatter_add_(1, ids[:, :1], torch.full((256, 1), 1e-4))
        value = distill(student, ids, p)
        self.assertGreater(float(value), 0.0)
        self.assertLess(float(value), 1e-8)

    def test_complete_day(self):
        text, dream = [], []
        refresh = []
        indices = [torch.randperm(608) for _ in range(3)]
        for event, value in schedule(indices):
            step = (len(text), len(dream))
            if event == "text":
                self.assertEqual(step[0], step[1])
                text.append(value)
            elif event == "refresh":
                self.assertEqual(value, step)
                refresh.append(step)
            else:
                self.assertEqual(event, "dream")
                self.assertTrue(refresh)
                dream.append(refresh[-1])
        self.assertTrue(torch.equal(torch.cat(text), torch.cat(indices)))
        self.assertEqual(refresh, [(1, 0), (38, 38), (76, 76), (114, 114), (114, 194)])
        self.assertEqual([dream.count(s) for s in refresh], [38, 38, 38, 80, 80])
        self.assertEqual((len(text), len(dream)), (114, 274))

    def test_grouped_forward_kl(self):
        torch.manual_seed(7)
        teacher = torch.randn(4, 9, 41)
        ids, probs = teacher_targets(teacher)
        student = teacher.clone()
        student[1:] += torch.randn_like(student[1:])
        got = per_dream(student, ids, probs)
        self.assertLess(float(got[0]), 1e-8)
        self.assertTrue((got[1:] > 0).all())
        torch.testing.assert_close(got.mean(), distill(student, ids, probs))
        for i in range(4):
            torch.testing.assert_close(got[i], distill(student[i], ids[i], probs[i]))
        with self.assertRaises(ValueError):
            per_dream(student, ids, probs[..., :-1])

    def test_sampling_and_fallback(self):
        scores = torch.zeros(2048)
        scores[:300] = 1
        counts = torch.zeros(2048, dtype=torch.long)
        gen = torch.Generator().manual_seed(7)
        idx = draw(counts, 16, scores, gen)
        self.assertTrue((idx[4:] < 300).all())
        for _ in range(273):
            idx = draw(counts, 16, scores, gen)
            self.assertEqual(len(idx.unique()), 16)
        self.assertEqual(counts.sum(), 4384)
        self.assertEqual(counts.max(), 5)
        for priority in (None, torch.zeros_like(scores)):
            fresh = torch.zeros_like(counts)
            idx = draw(fresh, 16, priority, gen)
            self.assertEqual(len(idx.unique()), 16)
        scores[0] = float("nan")
        with self.assertRaises(ValueError):
            draw(counts, 16, scores, gen)

    def test_no_training_window_is_an_evaluation_window(self):
        for direction in ("nl-de", "de-nl"):
            splits = lessons(direction)
            self.assertEqual(len(set(splits)), 3)
            self.assertFalse(set(splits) & {"nl", "de", "wiki", "c4"})
        for day in range(1, 4):
            for ix in text_order(0, day, False):
                self.assertEqual(ix.sort().values.tolist(), list(range(608)))

    def test_full_vocabulary_evaluation(self):
        teacher = torch.randn(4, 130, 37, dtype=torch.float64).log_softmax(-1)
        student = torch.randn_like(teacher).log_softmax(-1)
        ref = F.kl_div(student, teacher, log_target=True, reduction="none").sum(-1).mean(1)
        torch.testing.assert_close(divergence(teacher, student), ref)

    def test_checkpoint_restores_adam_and_checks_identity(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "switch.pt"
            param = nn.Parameter(torch.tensor([0.5]))
            optimizer = torch.optim.Adam([param], lr=1e-5, foreach=False)
            identity = dict(seed=0, day=1, arm="switch")

            def step():
                optimizer.zero_grad(set_to_none=True)
                param.square().sum().backward()
                optimizer.step()

            step()
            save_checkpoint(path, identity, [param], optimizer, 22.0)
            step()
            expected = param.detach().clone()
            with self.assertRaises(ValueError):
                restore(path, dict(identity, seed=1), [param], optimizer)
            self.assertEqual(restore(path, identity, [param], optimizer), 22.0)
            self.assertEqual(optimizer.state[param]["step"], 1)
            step()
            self.assertTrue(torch.equal(param, expected))

    def test_summary_requires_all_six_pairs_from_one_protocol(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(FileNotFoundError):
                load_results(root)
            for direction in DIRECTIONS:
                for seed in range(3):
                    trial = dict(direction=direction, seed=seed, smoke=False, protocol="v1")
                    path = root / f"{direction}-{seed}" / "result.json"
                    path.parent.mkdir()
                    path.write_text(json.dumps(trial))
            self.assertEqual(len(load_results(root)), 6)
            for wrong in (dict(smoke=True), dict(seed=0), dict(protocol="v2")):
                path.write_text(json.dumps(trial | wrong))
                with self.assertRaises(ValueError):
                    load_results(root)

    def test_gain_and_drift_use_the_right_language(self):
        def row(ce, kl):
            return dict(ce=ce, kl=kl)

        scores = {
            "nl": {"switch": row(2.0, 0), "B": row(2.1, 0.1), "K": row(2.2, 0.2)},
            "de": {"switch": row(2.5, 0), "B": row(2.0, 0.3), "K": row(1.9, 0.4)},
        }
        trial = dict(seed=0, scores=scores, work_seconds={"B": 60, "K": 120})
        for direction, delta, gain, kl in [("nl-de", 0.2, 0.6, 0.2), ("de-nl", -0.6, -0.2, 0.4)]:
            k = summarize([dict(trial, direction=direction)])[1]
            self.assertAlmostEqual(k["first_delta"], delta)
            self.assertAlmostEqual(k["second_gain"], gain)
            self.assertAlmostEqual(k["first_kl"], kl)
