"""Offline checks for SFT, inference, RLHF planning and the loss branches."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from georod.config import check_swift, load
from georod.dataset.grounding import read_rows, load_records
from georod.metrics import evaluate
from georod.pipelines.train.training import schedule, run
from georod.dataset.batches import microbatches
from georod.rewards import Decision
from georod.rollout.protocol import align_replies
from tiny_qwen import DATA, DEPS, make_checkpoint


class MainProtocolTests(unittest.TestCase):
    def test_main_budget(self):
        cfg = load()
        self.assertEqual((cfg.batch_size, cfg.accumulation, cfg.group_size), (4, 2, 8))
        self.assertEqual((cfg.sft_lr, cfg.lr), (1e-5, 1e-6))
        self.assertEqual((cfg.temperature, cfg.top_p, cfg.max_new_tokens), (.7, .95, 64))
        self.assertEqual(schedule(12181, "sft", cfg), (8, 1523))
        self.assertEqual(schedule(12181, "rlhf", cfg), (14, 870))
        self.assertEqual([len(c) for c in microbatches(14, 2)], [7, 7])

    def test_sft_plan_enforces_microbatch_capacity(self):
        with self.assertRaisesRegex(ValueError, "at most 8"):
            schedule(18, "sft", load(), queries_per_step=9)
        self.assertEqual(schedule(18, "sft", load(), queries_per_step=8), (8, 3))

    def test_rlhf_stops_before_loading_data(self):
        stderr = StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp)/"missing.jsonl"
            with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                run("rlhf", ["--data", str(missing)])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("after paper acceptance", stderr.getvalue())

    def test_rlhf_plan(self):
        stdout = StringIO()
        with redirect_stdout(stdout):
            run("rlhf", ["--plan", "--data", str(DATA), "--benchmark", "custom",
                         "--queries-per-step", "2"])
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["stage"], "rlhf")
        self.assertEqual((report["queries"], report["queries_per_step"], report["steps"]), (4, 2, 2))

    def test_sft_best_of_eight_requires_eight(self):
        candidates = DATA.parent/"predictions.jsonl"
        with tempfile.TemporaryDirectory() as tmp:
            short = Path(tmp)/"short.jsonl"
            records = [dict(r, samples=r["samples"][:7]) for _, r in read_rows(candidates)]
            short.write_text("".join(json.dumps(r)+"\n" for r in records))
            with self.assertRaisesRegex(ValueError, "independent"):
                evaluate(DATA, short, expected_samples=8)
            with self.assertRaisesRegex(ValueError, "Table VIII"):
                evaluate(DATA, candidates, short, expected_samples=8)

    def test_vllm_preserves_group_identity(self):
        tickets = ["a", "b"]
        prompts = [[1], [1]]
        items = [dict(prompt_ids=[1], ticket=ticket, samples=[[i]]*8)
                 for i, ticket in enumerate(tickets)]
        self.assertEqual(align_replies(items[::-1], tickets, prompts, load(), 2)[1], [[1]]*8)
        for invalid in ([items[0], items[0]], [items[0], dict(items[1], samples=[[1]]*7)]):
            with self.assertRaises(ValueError):
                align_replies(invalid, tickets, prompts, load(), 2)


@unittest.skipUnless(all(find_spec(x) for x in (*DEPS, "modelscope", "accelerate")), "needs Swift dependencies")
@patch.dict(os.environ, HF_HUB_OFFLINE="1", MODELSCOPE_OFFLINE="1", DO_NOT_TRACK="1")
class NativeTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root/"init"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(33)
            make_checkpoint(self.base)

    def test_sft_reload_and_inference(self):
        import torch
        from safetensors.torch import load_file
        from georod.predict import main
        self.assertEqual(check_swift(), "4.0.0.dev0")
        dest = self.root/"sft"
        run("sft", ["--model", str(self.base), "--data", str(DATA), "--benchmark", "custom",
                    "--device", "cpu", "--out", str(dest), "--queries-per-step", "2", "--max-steps", "1"])
        source = dest/"student"
        old = load_file(self.base/"model.safetensors")["lm_head.weight"]
        new = load_file(source/"model.safetensors")["lm_head.weight"]
        self.assertFalse(torch.equal(old, new))
        self.assertTrue(json.loads((source/"config.json").read_text())["text_config"]["use_cache"])
        log = json.loads((dest/"train.jsonl").read_text())
        self.assertEqual((log["step"], log["queries"], log["accumulations"]), (1, 2, 1))
        out = self.root/"infer"
        main(["--model", str(source), "--data", str(DATA), "--device", "cpu",
              "--benchmark", "custom", "--out", str(out), "--samples", "8"])
        scores = evaluate(DATA, out/"predictions.jsonl", expected_samples=8)
        self.assertEqual((scores["queries"], scores["G"]), (4, 8))

    def test_mixed_losses_with_fixed_decisions_and_frozen_reference(self):
        import torch
        from types import SimpleNamespace
        from georod.callbacks.teacher_refresh import Stats
        from georod.pipelines.train.rlhf import prepare_roles
        from georod.model import targets
        from swift.rlhf_trainers.georod_trainer import query_update
        cfg = load()
        roles = prepare_roles(SimpleNamespace(device="cpu", aux_device=None, stage="rlhf", model=self.base), cfg)
        row = load_records(DATA)[0]
        target = tuple(row["bbox_2d"])
        seqs = [targets(roles.processor, target, "cpu").tolist()] * cfg.group_size
        # Mock only the router. Identical responses get fixed, synthetic decisions
        # to exercise both real losses and backward passes independently of routing.
        good = Decision(target, 1, 1, 1, "good", grpo=True, vpd=False)
        ambiguous = Decision(target, 1, 1, -.25, "ambiguous", grpo=True, vpd=False)
        failed = Decision(target, 1, 1, 0, "failed", grpo=False, vpd=True)
        decisions = [good, ambiguous, failed] * 2 + [good, ambiguous]
        stats, trace = Stats(), []
        with patch("swift.rlhf_trainers.georod_trainer.route", return_value=decisions) as router:
            counts = query_update(roles.student, roles.teacher, roles.reference, roles.processor,
                                  row, cfg, stats, sampled_ids=seqs, trace=trace)
        router.assert_called_once()
        self.assertEqual(len(router.call_args.args[0]), cfg.group_size)
        self.assertEqual([counts[k] for k in ("good", "ambiguous", "failed")], [3, 3, 2])
        self.assertEqual((counts["grpo_count"], counts["vpd_count"]), (6, 2))
        self.assertEqual(stats.kd_count, 2)
        self.assertEqual([item["label"] for item in trace], [d.label for d in decisions])
        for item in trace:
            self.assertEqual(item["vpd"], item["kd"] is not None)
            self.assertNotEqual(item["grpo"], item["vpd"])
            self.assertEqual(item["rl_denominator"], 6)
        self.assertTrue(torch.isfinite(roles.student.lm_head.weight.grad).all())
        self.assertGreater(roles.student.lm_head.weight.grad.abs().sum().item(), 0)
        self.assertIsNone(roles.teacher.lm_head.weight.grad)
        self.assertIsNone(roles.reference.lm_head.weight.grad)
