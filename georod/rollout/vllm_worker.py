"""Isolated process entry. Needs only vLLM, Pillow and the local policy files."""
import json
import os
from pathlib import Path
import sys


def worker(path):
    from PIL import Image
    from vllm import LLM, SamplingParams

    req = json.loads((path/"request.json").read_text(encoding="utf-8"))
    jobs = req.pop("jobs")
    tickets = req.pop("tickets", None)
    if tickets is not None and (len(tickets) != len(jobs) or len(set(tickets)) != len(jobs)):
        raise ValueError("Each vLLM job needs one unique ticket")
    llm = LLM(model=str(path/"policy"), trust_remote_code=False,
              tensor_parallel_size=len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")),
              seed=req.pop("seed"), generation_config="vllm",
              max_model_len=int(os.environ.get("GEOROD_MAX_MODEL_LEN", "12000")))
    inputs = []
    for job in jobs:
        with Image.open(job["image"]) as im:
            inputs.append({"prompt": job["prompt"], "multi_modal_data": {"image": im.convert("RGB")}})
    # The synchronous LLM.generate interface returns one result per input in
    # request order. Tickets let the parent verify the subsequent file exchange.
    outputs = llm.generate(inputs, SamplingParams(**req), use_tqdm=False)
    if len(outputs) != len(jobs):
        raise ValueError("Incomplete vLLM generation")
    replies = []
    for i, res in enumerate(outputs):
        reply = {"prompt_ids": list(res.prompt_token_ids),
                 "samples": [list(o.token_ids) for o in res.outputs]}
        if tickets is not None:
            reply["ticket"] = tickets[i]
        replies.append(reply)
    (path/"result.json").write_text(json.dumps(replies), encoding="utf-8")


if __name__ == "__main__":
    worker(Path(sys.argv[1]))
