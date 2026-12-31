import math
import unittest
import torch

try:
    from feedback_metrics import next_token_kl, prepare_teacher, phase_one_parity
except ImportError:
    next_token_kl = prepare_teacher = phase_one_parity = None


class FeedbackTests(unittest.TestCase):
    def test_kl_direction_at_fixed_contexts(self):
        self.assertIsNotNone(next_token_kl)
        p0 = torch.tensor([[[.75, .25], [.25, .75]]]).log()
        pt = torch.tensor([[[.5, .5], [.25, .75]]]).log()
        expected = (.75*math.log(1.5) + .25*math.log(.5))/2
        self.assertAlmostEqual(next_token_kl(p0, pt).item(), expected, places=6)
        self.assertEqual(next_token_kl(p0, p0).item(), 0.0)

    def test_offloaded_adamw_accepts_study_rate(self):
        from offload_adam import OffloadAdam
        p = torch.nn.Parameter(torch.tensor([1.0, -0.5]))
        q = torch.nn.Parameter(p.detach().clone())
        opt = OffloadAdam([p], "cpu", lr=3e-5)
        reference = torch.optim.AdamW([q], lr=3e-5, weight_decay=0., foreach=False)
        for grad in ([0.1, 0.3], [0.2, -0.1]):
            p.grad = torch.tensor(grad)
            q.grad = p.grad.clone()
            opt.step()
            reference.step()
        torch.testing.assert_close(p, q, rtol=0, atol=0)

    def test_only_rolling_teacher_refreshes_after_first_phase(self):
        self.assertIsNotNone(prepare_teacher)
        for arm in ("fixed", "rolling"):
            student = torch.nn.Linear(2, 1, bias=False)
            teacher = torch.nn.Linear(2, 1, bias=False)
            with torch.no_grad():
                student.weight.fill_(1)
                teacher.weight.fill_(1)
            prepare_teacher(teacher, student, arm, 0)
            with torch.no_grad(): student.weight.fill_(2)
            self.assertEqual(teacher.weight[0,0].item(), 1)
            prepare_teacher(teacher, student, arm, 1)
            with torch.no_grad(): student.weight.fill_(3)
            self.assertEqual(teacher.weight[0,0].item(), 2 if arm=="rolling" else 1)
            self.assertFalse(teacher.training or teacher.weight.requires_grad)

    def test_phase_one_requires_exact_generated_tokens(self):
        self.assertIsNotNone(phase_one_parity)
        a = dict(generated=[[12,14]],source_ids=[4], per_window={"code":[1.,2.]},
                 kl_per_window={"code":[.1,.2]},step_losses=[3.],end_signature="same")
        self.assertLessEqual(phase_one_parity(a,a)["max_metric_error"],1e-5)
        with self.assertRaises(ValueError):
            phase_one_parity(a,dict(a,generated=[[12,15]]))
        with self.assertRaises(ValueError):
            phase_one_parity(a,dict(a,per_window={"code":[1.]}))

if __name__=="__main__":
    unittest.main()
