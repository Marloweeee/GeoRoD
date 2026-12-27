"""Small random Qwen3-VL for offline training and inference tests."""
from pathlib import Path


DATA = Path(__file__).resolve().parents[1] / "examples" / "queries.jsonl"
DEPS = ("torch", "torchvision", "transformers", "tokenizers", "safetensors", "PIL", "numpy")


def make_checkpoint(path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import (
        Qwen2TokenizerFast, Qwen2VLImageProcessorFast, Qwen3VLConfig,
        Qwen3VLForConditionalGeneration, Qwen3VLProcessor, Qwen3VLVideoProcessor,
    )

    chars = [chr(i) for i in range(33, 127)] + ["Ġ"]  # ByteLevel uses Ġ for a space.
    backend = Tokenizer(models.BPE({c: i for i, c in enumerate(chars)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = Qwen2TokenizerFast(tokenizer_object=backend, additional_special_tokens=[
        "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>",
    ])
    processor = Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessorFast(
            patch_size=16, size={"shortest_edge": 1024, "longest_edge": 4096}),
        tokenizer=tokenizer, video_processor=Qwen3VLVideoProcessor(),
        chat_template=(
            "{{ messages[0].content[0].text }}<|vision_start|><|image_pad|>"
            "<|vision_end|>{{ messages[1].content[1].text }} Assistant:"),
    )
    config = Qwen3VLConfig(
        image_token_id=processor.image_token_id, video_token_id=processor.video_token_id,
        vision_start_token_id=processor.vision_start_token_id,
        vision_end_token_id=processor.vision_end_token_id,
        text_config=dict(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                         head_dim=16, eos_token_id=tokenizer.eos_token_id,
                         pad_token_id=tokenizer.pad_token_id,
                         rope_scaling={"rope_type": "default", "mrope_section": [4, 2, 2]}),
        vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2,
                           out_hidden_size=32, num_position_embeddings=16,
                           deepstack_visual_indexes=[]),
    )
    model = Qwen3VLForConditionalGeneration(config)
    # Avoid accidental image placeholders and early EOS from random weights.
    model.generation_config.suppress_tokens = tokenizer.all_special_ids
    model.save_pretrained(path)
    processor.save_pretrained(path)


