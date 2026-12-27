"""Checks of the public method components, without checkpoints or datasets."""
import json
import math
import unittest
from importlib.util import find_spec

from georod.config import load
from georod.template.privileged import teacher_image
from georod.loss.place_value import token_weights
from georod.rewards import Decision, classify, parse_box, route, score_response
from georod.callbacks.teacher_refresh import Refresh, Stats

HAS_TORCH = find_spec("torch") is not None
HAS_IMAGES = find_spec("PIL") and find_spec("numpy")
if HAS_TORCH:
    import torch
    from georod.loss.grpo import grpo, log_probs
    from georod.loss.vpd import vpd

TARGET = (0, 0, 1000, 1000)


def box(width):
    return json.dumps({"bbox_2d": [0, 0, width, 1000]})


class RewardTests(unittest.TestCase):
    def test_table_i(self):
        cfg = load()
        self.assertEqual((cfg.alpha, cfg.beta, cfg.gamma, cfg.kappa, cfg.tau_hit),
                         (.6, .3, .1, .2, .5))
        self.assertEqual((cfg.tau_g, cfg.tau_f, cfg.delta), (.5, .3, .5))
        self.assertEqual((cfg.cue, cfg.eta, cfg.l_max, cfg.w_nc), ("gaussian", 1, 3, .1))
        self.assertEqual((cfg.clip, cfg.beta_kl, cfg.lambda_vpd), (.2, .04, .25))
        self.assertEqual((cfg.warmup, cfg.window, cfg.interval, cfg.consecutive), (80, 60, 10, 4))
        self.assertEqual((cfg.min_progress, cfg.max_failed, cfg.max_kd, cfg.max_anchor),
                         (.01, .55, .02, .3))

    def test_invalid_box_penalty(self):
        cfg = load()
        self.assertEqual(parse_box("[" + box(1000) + "]"), TARGET)
        bad = ["?", "{}", box(0), box(-1), box(1001), box(True), box(float("nan")),
               '{"bbox_2d":[0,10,1,9]}']
        for response in bad:
            with self.subTest(response=response):
                score = score_response(response, TARGET, cfg)
                self.assertEqual((score.box, score.iou, score.reward), (None, 0, -.2))

    def test_geometric_reward(self):
        cfg = load()
        for width, expected in [(1000, 1), (500, .55), (400, .36)]:
            with self.subTest(width=width):
                score = score_response(box(width), TARGET, cfg)
                self.assertAlmostEqual(score.iou, width / 1000)
                self.assertAlmostEqual(score.reward, expected)


class RoutingInterfaceTests(unittest.TestCase):
    def test_route_release_notice(self):
        cfg = load()
        with self.assertRaisesRegex(NotImplementedError, "after paper acceptance"):
            route([box(1000)] * cfg.group_size, TARGET, cfg)

    def test_classify_release_notice(self):
        with self.assertRaisesRegex(NotImplementedError, "after paper acceptance"):
            classify(True, 1, 0, load())


class DistillationTests(unittest.TestCase):
    def test_decimal_and_duplicate_fields(self):
        text = '{"bbox_2d":[12.5,34.5,123,234]}'
        self.assertEqual(parse_box(text), (12.5, 34.5, 123, 234))
        weights = token_weights(list(text), load())
        self.assertEqual(weights[text.index("12.5"):][:4], [2, 1, .1, 1])
        self.assertEqual(weights[text.index("123"):][:7], [3, 2, 1, .1, 3, 2, 1])
        duplicate = '{"bbox_2d":[1,2,3,4],"bbox_2d":[2,3,4,5]}'
        self.assertIsNone(parse_box(duplicate))
        self.assertEqual(token_weights(list(duplicate), load()), [.1]*len(duplicate))

    def test_digits_are_scoped_to_coordinates(self):
        pieces = ['{"bbox_', '2', 'd":[', '1', '2', '3', ',', '45', ',', '6', ',',
                  '1', '0', '0', '0', ']}']
        expected = [.1, .1, .1, 3, 2, 1, .1, 2, .1, 1, .1, 3, 3, 2, 1, .1]
        self.assertEqual(token_weights(pieces, load()), expected)
        self.assertEqual(token_weights(["bad", "9"], load()), [.1, .1])

    @unittest.skipUnless(HAS_IMAGES, "requires Pillow and NumPy")
    def test_gaussian_cue_both_bandwidths_and_original_pixels(self):
        from PIL import Image
        image = Image.new("RGB", (25, 15), (80, 110, 150))
        original = image.tobytes()
        # Both boxes center on pixel (7, 7). The probe is ten pixels away.
        for target, variance in [((280, 460, 320, 540), .1 * 15**2), ((100, 400, 500, 600), 15**2)]:
            cue = teacher_image(image, target, load())
            self.assertEqual(cue.getpixel((7, 7)), (160, 220, 255))
            expected = round(80 * (1 + math.exp(-100 / (2 * variance))))
            self.assertEqual(cue.getpixel((17, 7))[0], expected)
            self.assertEqual(image.tobytes(), original)



class RefreshTests(unittest.TestCase):
    def test_default_timing_and_inclusive_safety_and_anchor(self):
        monitor = Refresh(load())
        log = [monitor.update(Stats(20, 8 if step <= 80 else 12, 11, .22, 11, 6))
               for step in range(1, 121)]
        self.assertIsNone(log[78]["baseline"])
        self.assertEqual(log[79]["baseline"], .4)
        self.assertEqual([s["step"] for s in log if s["gates"]], [90, 100, 110, 120])
        self.assertEqual([s["step"] for s in log if s["action"] == "copy"], [120])
        self.assertEqual(log[-1]["streak"], 0)
        self.assertAlmostEqual(log[-1]["baseline"], (.4 * 20 + .6 * 40) / 60)

    def test_each_gate_breaks_consecutive_checks(self):
        cfg = load()
        cfg.warmup = cfg.window = cfg.interval = 1
        cfg.consecutive = 2
        base = Stats(2, .8, 1, .01, 1, .2)
        ok = Stats(2, .82, 1, .01, 1, .2)
        for gate, bad in [("progress", base), ("safety", Stats(2, 1, 2, .01, 2, .2)),
                          ("safety", Stats(2, 1, 1, .02000001, 1, .2)), ("safety", Stats(2, 1)),
                          ("anchor", Stats(2, 1, 1, .01, 1, .7))]:
            with self.subTest(gate=gate, bad=bad):
                monitor = Refresh(cfg)
                monitor.update(base)
                self.assertEqual(monitor.update(ok)["streak"], 1)
                blocked = monitor.update(bad)
                self.assertFalse(blocked["gates"][gate])
                self.assertEqual(blocked["streak"], 0)
                self.assertEqual(monitor.update(ok)["action"], "hold")
                self.assertEqual(monitor.update(ok)["action"], "copy")
                self.assertFalse(monitor.update(ok)["gates"]["progress"])

    def test_safety_averages_only_failed_rollouts(self):
        monitor = Refresh(load())
        # Fixed labels isolate the monitor from routing.
        passed = Decision(TARGET, 1, 1, 0, "good", grpo=True, vpd=False)
        failed = Decision(TARGET, 1, 1, 0, "failed", grpo=False, vpd=True)
        first, second = Stats(), Stats()
        first.add(passed, .1, 1)
        first.add(failed, .2, .01)
        second.add(failed, .3, .02)
        second.add(failed, .4, .03)
        monitor.update(first)
        report = monitor.update(second)
        self.assertAlmostEqual(report["kd"], .02)
        self.assertEqual((report["failed_rate"], report["anchor"]), (.75, .25))



@unittest.skipUnless(HAS_TORCH, "requires PyTorch")
class ObjectiveTests(unittest.TestCase):
    def test_reverse_kl_token_mean_and_unweighted_monitor(self):
        student = torch.tensor([[.8, .2], [.5, .5]]).log().requires_grad_()
        teacher = torch.tensor([[.5, .5], [.9, .1]]).log().requires_grad_()
        first = .8 * math.log(1.6) + .2 * math.log(.4)
        second = .5 * math.log(25 / 9)
        loss, kd = vpd(student, teacher, [3, .1])
        self.assertAlmostEqual(loss.item(), (3 * first + .1 * second) / 2, places=6)
        self.assertAlmostEqual(kd.item(), (first + second) / 2, places=6)
        self.assertFalse(kd.requires_grad)
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertGreater(student.grad[0, 0].item(), 0)
        self.assertLess(student.grad[1, 0].item(), 0)
        with self.assertRaises(ValueError):
            vpd(student, teacher, [3])

    def test_grpo_signed_clipping_drift_and_token_mean(self):
        logits = torch.tensor([[.3, .7], [.9, .1]]).log().requires_grad_()
        old = torch.tensor([.2, .2]).log().requires_grad_()
        ref = torch.tensor([.6, .1]).log().requires_grad_()
        # Ratios 1.5 and 0.5. Only the first token has nonzero reference drift.
        cases = [(2, 2.4 + 1, [-.02, -.5]), (-2, -3 - 1.6, [1.48, 0])]
        for advantage, surrogate, gradient in cases:
            current = log_probs(logits, torch.tensor([0, 1]))
            current.retain_grad()
            loss = grpo(current, old, ref, advantage, load())
            self.assertAlmostEqual(loss.item(), (.04 * (1 - math.log(2)) - surrogate) / 2, places=6)
            loss.backward()
            torch.testing.assert_close(current.grad, torch.tensor(gradient))
        self.assertGreater(logits.grad.abs().sum().item(), 0)
        self.assertIsNone(old.grad)
        self.assertIsNone(ref.grad)
