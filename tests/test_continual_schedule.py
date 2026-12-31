"""Reference budgets and deterministic arrivals for the GPT-2 experiments."""

import json
from pathlib import Path
import unittest

from swift_training import continual_schedule as schedule


class ScheduleTests(unittest.TestCase):
    def test_pinned_protocol_schedules_every_arm_on_the_38_day_snapshot(self):
        from swift_training.continual_data import domain_slices

        path = Path(__file__).resolve().parents[1] / "recipes/gpt2-continual-v1.json"
        protocol = json.loads(path.read_text())
        days = list(domain_slices(protocol["phases"], protocol["day_windows"]))
        self.assertEqual(len(days), 38)
        self.assertEqual(days[14], {"german": (3840, 4320), "dutch": (0, 160)})
        self.assertEqual(days[-1], {"german": (6080, 6720)})
        settings = schedule.Settings(day_windows=protocol["day_windows"], **protocol["settings"])
        for arm in protocol["arms"]:
            day = schedule.plan_day(arm, seed=protocol["seeds"][0], day=15, settings=settings)
            self.assertEqual({*day.train, *day.held_out}, set(range(640)))
            self.assertTrue(set(day.train).isdisjoint(day.held_out))
            self.assertEqual(sum(e.kind == "text" for e in day.events), 114)

    def test_reference_arms_keep_their_training_budgets(self):
        expected = {
            "finetune_nodream": (114, 0),
            "finetune_free": (114, 274),
            "day_whole_morning_evening_dawn": (114, 274),
            "day_whole_morning_evening_shuffled": (114, 274),
            "day_whole_ema_2day": (114, 274),
            "day_whole_ema_2day_shuffled": (114, 274),
            "day_whole_morning_evening_once": (114, 274),
            "once_nodream": (114, 0),
        }
        for arm, (text_steps, dream_steps) in expected.items():
            with self.subTest(arm=arm):
                plan = schedule.plan_day(arm, seed=0, day=1)
                self.assertEqual(len(plan.train), 608)
                self.assertEqual(len(plan.held_out), 32)
                self.assertFalse(set(plan.train) & set(plan.held_out))
                self.assertEqual(sum(e.kind == "text" for e in plan.events), text_steps)
                self.assertEqual(sum(e.kind == "dream" for e in plan.events), dream_steps)
                self.assertEqual(sum(e.count for e in plan.events if e.kind == "pool"),
                                 2048 if dream_steps else 0)

    def test_ema_microsleeps_follow_reference_allocation(self):
        plan = schedule.plan_day("day_whole_ema_2day", seed=0, day=1)
        self.assertEqual(plan.anchor, "ema")
        pools = [e.count for e in plan.events if e.kind == "pool"]
        self.assertEqual(pools, [108, 215, 216, 216, 215, 216, 215, 216, 215, 216])
        block_steps = [sum(e.kind == "dream" and e.phase == "block" and e.stretch == i
                           for e in plan.events) for i in range(10)]
        self.assertEqual(block_steps, [8, 17, 17, 17, 17, 17, 16, 17, 17, 17])
        probes = [(e.label, e.arrival) for e in plan.events
                  if e.kind == "probe" and e.label in ("0.25", "0.5", "0.75")]
        self.assertEqual(probes, [("0.25", 10), ("0.5", 19), ("0.75", 29)])

    def test_once_passes_do_not_reorder_unseen_or_held_out_text(self):
        plan = schedule.plan_day("day_whole_morning_evening_once", seed=1, day=2)
        text = [event for event in plan.events if event.kind == "text"]
        arrived = [event for event in text if event.phase == "day"]
        evening = [event for event in text if event.phase == "evening"]
        self.assertEqual((len(arrived), len(evening)), (38, 76))
        self.assertEqual(tuple(i for e in arrived for i in e.indices), plan.train)
        for start in (0, 38):
            self.assertCountEqual([i for e in evening[start:start + 38] for i in e.indices],
                                  plan.train)
        self.assertEqual(plan.events[-1].label, "1")
        control = schedule.plan_day("once_nodream", seed=1, day=2)
        self.assertEqual([event for event in control.events if event.kind == "text"], text)

    def test_shuffled_repeats_only_use_arrived_windows(self):
        plan = schedule.plan_day("day_whole_ema_2day_shuffled", seed=0, day=1)
        for event in plan.events:
            if event.kind == "text":
                self.assertEqual(len(set(event.indices)), 16)
                self.assertLessEqual(set(event.indices), set(plan.train[:event.arrival * 16]))

    def test_random_streams_separate_arrivals_passes_and_pool_writing(self):
        arm = "day_whole_morning_evening_dawn"
        first = schedule.plan_day(arm, seed=7, day=3)
        same = schedule.plan_day(arm, seed=7, day=3)
        shuffled = schedule.plan_day("day_whole_morning_evening_shuffled", seed=7, day=3)
        self.assertEqual(first, same)
        self.assertEqual(first.train, shuffled.train)
        self.assertNotEqual(first.train, schedule.plan_day(arm, seed=7, day=4).train)
        self.assertEqual([e.seed for e in first.events if e.kind == "pool"],
                         [e.seed for e in shuffled.events if e.kind == "pool"])
        self.assertNotEqual(schedule.derive_seed(7, 3, "pool", rank=0),
                            schedule.derive_seed(7, 3, "pool", rank=1))

    def test_rejects_partial_training_batches_and_too_small_pools(self):
        with self.assertRaisesRegex(ValueError, "divisible"):
            schedule.plan_day("finetune_free", seed=0, day=1,
                              settings=schedule.Settings(held_out_windows=31))
        with self.assertRaisesRegex(ValueError, "pool"):
            schedule.plan_day("finetune_free", seed=0, day=1,
                              settings=schedule.Settings(pool_size=8))
