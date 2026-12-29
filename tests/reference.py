"""Writes the scores that Transformers gives, for the tests to compare with.

    python tests/reference.py tiny [MODEL..]          # tests/data
    python tests/reference.py real FOLDER TEXT OUT    # a published model
    python tests/reference.py layers FOLDER TEXT OUT  # one that is larger than the memory

Needs torch, transformers and safetensors.
"""

import json
import re
import sys
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    FineGrainedFP8Config,
    GptOssConfig,
    LlamaConfig,
    Mxfp4Config,
    Qwen2Config,
    Qwen3_5MoeTextConfig,
    Qwen3_5TextConfig,
    Qwen3Config,
    Qwen3MoeConfig,
    Qwen3NextConfig,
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
SHARED = dict(
    num_experts=6, moe_intermediate_size=32, shared_expert_intermediate_size=48
)
LINEAR = dict(
    num_hidden_layers=3,
    layer_types=["linear_attention", "full_attention", "linear_attention"],
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
    rope_parameters={
        "rope_type": "default",
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.25,
    },
)


def fp8(weights):
    """Converts the attention and the experts, as Qwen does."""
    block, new = 16, {}
    for name, weight in weights.items():
        new[name] = weight
        if re.search(r"self_attn\.._proj|experts?\.|in_proj_qkvz|out_proj", name):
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


def without(sizes, name):
    return {key: value for key, value in sizes.items() if key != name}


def nested(weights):
    """Puts the model into a larger one, which could also read pictures."""
    new, experts = {}, {}
    for name, weight in weights.items():
        name = re.sub(r"^model\.", "model.language_model.", name)
        if found := re.match(r"(.*\.experts)\.(\d+)\.(\w+)_proj\.weight$", name):
            layer, expert, part = found.groups()
            experts.setdefault(layer, {})[part, int(expert)] = weight
        else:
            new[name] = weight
    # The files have the experts of a layer in two pieces.
    for layer, parts in experts.items():
        count = len(parts) // 3
        stack = lambda part: torch.stack([parts[part, i] for i in range(count)])
        new[layer + ".gate_up_proj"] = torch.cat([stack("gate"), stack("up")], 1)
        new[layer + ".down_proj"] = stack("down").contiguous()
    new["model.visual.patch_embed.proj.bias"] = torch.ones(3)
    new["mtp.norm.weight"] = torch.ones(3)
    return weights, new, None


# The settings, and how the files differ from what Transformers would write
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
            **without(SIZES, "head_dim"),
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
    "qwen2": (Qwen2Config(**without(SIZES, "head_dim")), None),
    "qwen3": (Qwen3Config(**SIZES), None),
    "qwen3_5": (Qwen3_5TextConfig(**SIZES | LINEAR), nested),
    "qwen3_5_moe": (Qwen3_5MoeTextConfig(**SIZES | EXPERTS | SHARED | LINEAR), nested),
    "qwen3_next": (Qwen3NextConfig(**SIZES | EXPERTS | SHARED | LINEAR), fp8),
    "qwen3_moe": (
        Qwen3MoeConfig(
            **SIZES | EXPERTS | dict(num_hidden_layers=4),
            decoder_sparse_step=2,  # with the next line, only the last has experts
            mlp_only_layers=[1],
            num_experts=6,
            moe_intermediate_size=32,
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
            if settings:
                config["quantization_config"] = settings
            else:
                kind = config["model_type"].removesuffix("_text")
                config = {
                    "model_type": kind,
                    "text_config": config,
                    "vision_config": {"model_type": kind, "depth": 1},
                    "image_token_id": 60,
                    "tie_word_embeddings": config["tie_word_embeddings"],
                }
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


def layers(folder, text, out):
    """The same as `real` for models that are too large for the memory. Each layer is
    only there while it runs. For plain weights and FP8."""
    tokens = AutoTokenizer.from_pretrained(folder)(Path(text).read_text()).input_ids
    tokens = torch.tensor(tokens)
    found = {"tokens": tokens.int()}
    config = AutoConfig.from_pretrained(folder)
    config = getattr(config, "text_config", None) or config
    files = [safe_open(file, "pt") for file in sorted(Path(folder).glob("*.safetensors"))]
    where = {
        name.replace("model.language_model.", "model."): (file, name)
        for file in files
        for name in file.keys()
    }

    def read(name):
        file, stored = where[name]
        weight = file.get_tensor(stored).cuda()
        if name + "_scale_inv" not in where:
            return weight
        scales = read(name + "_scale_inv").float()
        block = [-(-size // count) for size, count in zip(weight.shape, scales.shape)]
        assert all(size in (weight.shape[i], 128) for i, size in enumerate(block))
        wide = scales.repeat_interleave(block[0], 0).repeat_interleave(block[1], 1)
        return weight.float() * wide[: weight.shape[0], : weight.shape[1]]

    def fill(module, prefix, dtype):
        module.to_empty(device="cuda")
        for name, target in module.named_parameters():
            name = prefix + name
            if name in where:
                weight = read(name)
            else:
                # Transformers has all experts of a layer in one weight.
                start, part = name.rsplit(".", 1)
                assert start.endswith(".experts"), name
                parts = {"gate_up_proj": ["gate", "up"], "down_proj": ["down"]}[part]
                one = lambda i: torch.cat(
                    [read(f"{start}.{i}.{part}_proj.weight") for part in parts]
                )
                weight = torch.stack([one(i) for i in range(target.shape[0])])
            assert target.shape == weight.shape, name
            target.data.copy_(weight)

    for name in "float32", "bfloat16":
        dtype = getattr(torch, name)
        options = dict(
            dtype=dtype,
            attn_implementation="eager",
            experts_implementation="eager",
        )
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(config, **options).eval()
        rope = model.model.rotary_emb
        model.model.rotary_emb = type(rope)(config=config).cuda()
        fill(model.model.embed_tokens, "model.embed_tokens.", dtype)
        fill(model.model.norm, "model.norm.", dtype)
        head = "lm_head." if "lm_head.weight" in where else "model.embed_tokens."
        fill(model.lm_head, head, dtype)
        for i, layer in enumerate(model.model.layers):
            prefix = f"model.layers.{i}."
            before = lambda layer, _, prefix=prefix: fill(layer, prefix, dtype)
            layer.register_forward_pre_hook(before)
            layer.register_forward_hook(lambda layer, *_: layer.to("meta") and None)
        with torch.inference_mode():
            found[name] = model(tokens[None].cuda(), use_cache=False).logits[0].float().cpu()
        del model
    save_file(found, out)


if __name__ == "__main__":
    kinds = {"tiny": tiny, "real": real, "layers": layers}
    kinds[sys.argv[1]](*sys.argv[2:])
