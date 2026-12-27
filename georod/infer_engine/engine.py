"""Local single-query inference and isolated same-checkpoint teacher probes."""
import random
import time

import torch

from georod.template.privileged import teacher_image
from georod.model import decode, encode, generate, load_checkpoint, open_image, synchronize
from .protocol import InferRequest, InferResponse


class GroundingEngine:
    """Reuse one checkpoint, processor and the latest decoded RGB image."""

    def __init__(self, model, processor, cfg, device):
        self.model = model
        self.processor = processor
        self.cfg = cfg
        self.device = torch.device(device)
        self._image_path = None
        self._image = None
        self._probe_rng = random.Random(cfg.seed)

    @classmethod
    def from_checkpoint(cls, path, cfg, device, dtype="float32"):
        device = torch.device(device)
        model, processor = load_checkpoint(path, device, getattr(torch, dtype))
        return cls(model, processor, cfg, device)

    def _read_image(self, request):
        if self._image_path != request.image:
            self._image = open_image({"image": request.image})
            self._image_path = request.image
        if request.image_size is not None and request.image_size != self._image.size:
            raise ValueError(f"{request.id}: image_size disagrees with decoded image dimensions")
        return self._image

    def infer(self, request: InferRequest, samples=0) -> InferResponse:
        """Time only greedy generation. The sampled set never includes greedy."""
        if type(samples) is not int or samples < 0:
            raise ValueError("samples must be a nonnegative integer")
        inputs = encode(self.processor, self._read_image(request), request.query, self.device)
        synchronize(self.device)
        start = time.perf_counter()
        ids = generate(self.model, inputs, self.cfg)
        synchronize(self.device)
        elapsed = time.perf_counter() - start
        greedy = decode(self.processor, ids)
        draws = tuple(decode(self.processor, generate(self.model, inputs, self.cfg, True))
                      for _ in range(samples))
        return InferResponse(request.id, greedy, elapsed, draws)

    def teacher_probe(self, request: InferRequest, target):
        """Draw one teacher response without advancing the student's RNG streams."""
        image = teacher_image(self._read_image(request), target, self.cfg)
        seed = self._probe_rng.getrandbits(63)
        device = self.device
        # fork_rng always saves CPU state. Save the active accelerator as well.
        devices = [] if device.type == "cpu" else [device]
        kind = "cuda" if not devices else device.type
        with torch.random.fork_rng(devices=devices, device_type=kind):
            torch.default_generator.manual_seed(seed)
            if devices:
                state = torch.Generator(device=device).manual_seed(seed).get_state()
                getattr(torch, kind).set_rng_state(state, device)
            inputs = encode(self.processor, image, request.query, device)
            return decode(self.processor, generate(self.model, inputs, self.cfg, True))
