"""Native ms-swift 4.0 trainer. Imports are lazy at the factory boundary."""
import copy

import torch
from swift.template import get_template
from swift.trainers import Trainer, TrainingArguments
from transformers import TrainerCallback


class PolicyArguments(TrainingArguments):
    """One student replica. Additional visible devices may hold the auxiliary policies."""

    @property
    def n_gpu(self):
        # Avoid implicit DataParallel and automatic scaling of the number of
        # queries in a step when an auxiliary CUDA device is also visible.
        return min(super().n_gpu, 1)


class CommitUpdate(TrainerCallback):
    """Commit metrics and teacher state after the framework updates the student."""

    def __init__(self, recorder):
        self.recorder = recorder

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        # Swift may clear every gradient after a non-finite norm. A callback
        # tick alone is insufficient evidence that a real update took place.
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        if not gradients:
            raise FloatingPointError("Missing student gradients. Aborting before teacher refresh.")
        torch.nn.utils.get_total_norm(gradients, error_if_nonfinite=True)
        return control

    def on_step_end(self, args, state, control, optimizer=None, **kwargs):
        if getattr(optimizer, "step_was_skipped", False):
            raise FloatingPointError("Skipped student update. No metrics or teacher state committed.")
        self.recorder.finish(state.global_step)
        return control


class SwiftGeoRoDTrainer(Trainer):
    """Leave the optimizer, scheduler, step counter and callback dispatch to Swift."""

    def __init__(self, recorder, **kwargs):
        self.recorder = recorder
        super().__init__(callbacks=[CommitUpdate(recorder)], **kwargs)

    def _get_data_collator(self, args, template):
        # Retain variable-sized images and query boundaries. Encoding happens
        # in the method once the pre-update policy and optional cue are known.
        return lambda rows: {"rows": rows}

    def training_step(self, model, inputs, num_items_in_batch=None):
        if self.accelerator.unwrap_model(model) is not self.recorder.method.roles.student:
            raise RuntimeError("The rollout policy must be the optimizer's student")
        # Qwen3-VL is encoded directly from the processor. Suspend Swift's
        # training hook while sampling/scoring to avoid replacing input_ids
        # with an empty inputs_embeds entry on cached generation steps.
        with self.template.generate_context():
            loss = self.recorder.backward_step(inputs["rows"], self.state.global_step+1,
                                               self.accelerator.backward)
        return torch.tensor(loss, device=self.accelerator.device)


def run(recorder, rows, cfg, lr, size, steps):
    roles = recorder.method.roles
    student = roles.student
    device = next(student.parameters()).device
    options = PolicyArguments(
        output_dir=str(recorder.args.out/"swift"), seed=cfg.seed, data_seed=cfg.seed,
        use_cpu=device.type == "cpu", report_to=[], check_model=False, push_to_hub=False,
        remove_unused_columns=False, train_dataloader_shuffle=False,
        dataloader_drop_last=roles.reference is not None, dataloader_num_workers=0,
        dataloader_pin_memory=False, per_device_train_batch_size=size,
        # One dataloader batch is already a complete optimizer budget. The
        # method accumulates many per-response gradients within this batch.
        gradient_accumulation_steps=1, gradient_checkpointing=False,
        max_steps=steps, lr_scheduler_type="constant", optim="adamw_torch",
        learning_rate=lr, adam_beta2=0.999, weight_decay=0.0, max_grad_norm=1.0,
        save_strategy="no", disable_tqdm=True, logging_steps=1,
    )
    if options.world_size != 1:
        raise ValueError("Select one visible trainer device. Distributed updates are unsupported.")
    if device.type != options.device.type or (device.type == "cuda" and device.index != options.device.index):
        raise ValueError("Swift selected a different student device. Check CUDA_VISIBLE_DEVICES.")
    template = get_template(roles.processor, remove_unused_columns=False)
    # Swift may extend EOS and disable caches. Restore the policy's generation
    # contract before sampling and before exporting an inference checkpoint.
    generation = copy.deepcopy(student.generation_config)
    # HfConfigFactory touches nested configs too. Qwen3-VL keeps its cache
    # flag on the language submodel, not always on the multimodal config.
    cache_flags = {}
    for module in student.modules():
        config = getattr(module, "config", None)
        if hasattr(config, "use_cache"):
            cache_flags[id(config)] = (config, config.use_cache)
    try:
        trainer = SwiftGeoRoDTrainer(recorder=recorder, model=student, args=options,
                                     train_dataset=rows, template=template)
        student.generation_config = copy.deepcopy(generation)
        result = trainer.train()
        if result.global_step != steps:
            raise RuntimeError(f"Only {result.global_step} of {steps} updates completed")
    finally:
        template.remove_post_encode_hook()
        student.generation_config = generation
        for config, use_cache in cache_flags.values():
            config.use_cache = use_cache
        student.eval()
