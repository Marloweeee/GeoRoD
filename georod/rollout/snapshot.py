"""Step-local vLLM snapshot, request preparation and reply validation."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
from uuid import uuid4

from .protocol import align_replies
from .sampler import vocabulary_size


def sample_snapshot(model, processor, rows, cfg, step, python, devices):
    """Export the current policy once. Sample without giving the worker labels."""
    from ..model import encode, open_image, prompt, save

    rows = list(rows)
    if not rows:
        raise ValueError("An empty step cannot produce a rollout batch")
    if not devices or any(not d.strip() for d in devices.split(",")):
        raise ValueError("Supply dedicated CUDA devices for the vLLM worker")
    tickets = [uuid4().hex for _ in rows]
    jobs = [{"prompt": prompt(processor, r["query"]), "image": str(r["image"])}
            for r in rows]
    request = dict(jobs=jobs, tickets=tickets, n=cfg.group_size,
                   max_tokens=cfg.max_new_tokens, temperature=cfg.temperature,
                   top_p=cfg.top_p, seed=cfg.seed+step)
    with tempfile.TemporaryDirectory(prefix="georod-step-") as root:
        path = Path(root)
        save(model, processor, path/"policy")
        (path/"request.json").write_text(json.dumps(request), encoding="utf-8")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices, HF_HUB_OFFLINE="1",
                   VLLM_NO_USAGE_STATS="1", VLLM_WORKER_MULTIPROC_METHOD="spawn")
        worker = Path(__file__).resolve().with_name("vllm_worker.py")
        subprocess.run([python, str(worker), root], check=True, env=env)
        replies = json.loads((path/"result.json").read_text(encoding="utf-8"))
        prompts = []
        for row in rows:
            encoded = encode(processor, open_image(row), row["query"], "cpu")
            prompts.append(encoded["input_ids"][0].tolist())
        return align_replies(replies, tickets, prompts, cfg, vocabulary_size(model))
