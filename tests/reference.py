"""Writes the scores that Transformers gives, for the tests to compare with.

    python tests/reference.py tiny [MODEL..]          # tests/data
    python tests/reference.py real FOLDER TEXT OUT    # a published model

Needs torch, transformers and safetensors.
"""

import json
import re
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    FineGrainedFP8Config,
    GptOssConfig,
    LlamaConfig,
    Mxfp4Config,
    Qwen3Config,
    Qwen3MoeConfig,
)
from transformers.integrations.mxfp4 import convert_moe_packed_tensors

SIZES = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=48,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    max_position_embeddings=128,
)
EXPERTS = dict(num_experts_per_tok=3, num_hidden_layers=3)


def fp8(weights):
    """Converts the attention and the experts, as Qwen does."""
    block, new = 16, {}
    for name, weight in weights.items():
        new[name] = weight
        if re.search(r"self_attn\.._proj|experts", name):
            rows, columns = weight.shape
            shape = (-(-rows // block), -(-columns // block))
            scales = torch.rand(shape) * 0.004 + 0.002
            wide = scales.repeat_interleave(block, 0).repeat_interleave(block, 1)
            # 448 is the largest value. Anything above would become NaN.
            codes = (weight / wide[:rows, :columns]).clamp(-448, 448)
            codes = codes.to(torch.float8_e4m3fn)
            new[name] = codes
            new[name + "_scale_inv"] = scales
            weights[name] = codes.float() * wide[:rows, :columns]
    settings = {
        "quant_method": "fp8",
        "fmt": "e4m3",
        "activation_scheme": "dynamic",
        "weight_block_size": [block, block],
        "modules_to_not_convert": ["lm_head"],
    }
    return weights, new, settings


def mxfp4(weights):
    """Gives the experts random codes, as OpenAI stores them."""
    new = {}
    for name, weight in weights.items():
        if not name.endswith(("experts.gate_up_proj", "experts.down_proj")):
            new[name] = weight
            continue
        # Transformers has them as `[experts, in, out]`.
        experts, size, out = weight.shape
        codes = torch.randint(0, 256, (experts, out, size // 32, 16), dtype=torch.uint8)
        scales = torch.randint(121, 125, codes.shape[:3], dtype=torch.uint8)
        new[name + "_blocks"], new[name + "_scales"] = codes, scales
        plain = convert_moe_packed_tensors(codes, scales, dtype=torch.float32)
        assert plain.shape == weight.shape
        weights[name] = plain.contiguous()
    settings = {"quant_method": "mxfp4", "modules_to_not_convert": ["lm_head"]}
    return weights, new, settings


# The settings, and how to make the weights smaller
TINY = {
    "gpt_oss": (
        GptOssConfig(
            **SIZES
            | EXPERTS
            | dict(intermediate_size=64, num_local_experts=5, sliding_window=8),
            rope_parameters={
                "rope_type": "yarn",
                "rope_theta": 10000.0,
                "factor": 4.0,
                "original_max_position_embeddings": 32,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "truncate": False,
            },
        ),
        mxfp4,
    ),
    "llama": (
        LlamaConfig(
            **SIZES | dict(head_dim=None),
            tie_word_embeddings=True,
            rope_parameters={
                "rope_type": "llama3",
                "rope_theta": 10000.0,
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 64,
            },
        ),
        None,
    ),
    "qwen3": (Qwen3Config(**SIZES), None),
    "qwen3_moe": (
        Qwen3MoeConfig(
            **SIZES | EXPERTS | dict(num_hidden_layers=4),
            decoder_sparse_step=2,  # with the next line, only the last has experts
            mlp_only_layers=[1],
            num_experts=6,
            moe_intermediate_size=24,
            norm_topk_prob=True,
        ),
        fp8,
    ),
}


def scores(model, tokens):
    with torch.inference_mode():
        return model(tokens[None].to(model.device)).logits[0].float().cpu()


def tiny(*names):
    for name in names or TINY:
        config, convert = TINY[name]
        folder = Path(__file__).parent / "data" / name
        torch.manual_seed(0)
        options = dict(dtype=torch.float32, attn_implementation="eager")
        model = AutoModelForCausalLM.from_config(config, **options).eval()
        # Larger weights than usual, so that every part changes the scores
        with torch.no_grad():
            for weight in model.parameters():
                if weight.dim() >= 2:
                    weight.normal_(std=0.3)
                else:
                    weight.uniform_(0.5, 1.5)
        model.save_pretrained(folder)
        (folder / "generation_config.json").unlink()
        if convert:
            file = folder / "model.safetensors"
            weights, new, settings = convert(load_file(file))
            with tempfile.TemporaryDirectory() as plain:
                model.config.save_pretrained(plain)
                save_file(weights, Path(plain) / "model.safetensors", {"format": "pt"})
                model = AutoModelForCausalLM.from_pretrained(plain, **options).eval()
            save_file(new, file, {"format": "pt"})
            config = json.loads((folder / "config.json").read_text())
            config["quantization_config"] = settings
            (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        tokens = torch.randint(0, SIZES["vocab_size"], (40,))
        found = {"tokens": tokens.int(), "scores": scores(model, tokens)}
        save_file(found, folder / "expected.data")


def real(folder, text, out):
    tokens = AutoTokenizer.from_pretrained(folder)(Path(text).read_text()).input_ids
    tokens = torch.tensor(tokens)
    found = {"tokens": tokens.int()}
    # Small codes become plain values, so that nothing else is rounded.
    settings = getattr(AutoConfig.from_pretrained(folder), "quantization_config", None)
    kinds = {"fp8": FineGrainedFP8Config, "mxfp4": Mxfp4Config}
    plain = kinds[settings["quant_method"]](dequantize=True) if settings else None
    for name in "float32", "bfloat16":
        model = AutoModelForCausalLM.from_pretrained(
            folder,
            dtype=getattr(torch, name),
            attn_implementation="eager",
            experts_implementation="eager",
            quantization_config=plain,
            device_map="auto",  # what does not fit on the GPU stays on the CPU
        )
        found[name] = scores(model.eval(), tokens)
        del model
    save_file(found, out)


if __name__ == "__main__":
    {"tiny": tiny, "real": real}[sys.argv[1]](*sys.argv[2:])
