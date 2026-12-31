"""Writes the scores that Transformers gives, for the tests to compare with.

    python tests/reference.py tiny [MODEL..]          # tests/data
    python tests/reference.py real FOLDER TEXT OUT    # a published model
    python tests/reference.py layers FOLDER TEXT OUT  # one that is larger than the memory

Needs torch, transformers and safetensors. Ling needs a newer version of transformers than
5.27.
"""

import json
import re
import sys
import tempfile
from functools import partial
from pathlib import Path
from types import MethodType

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import (
    AfmoeConfig,
    ApertusConfig,
    ArceeConfig,
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    DeepseekV3Config,
    Ernie4_5Config,
    Exaone4Config,
    ExaoneConfig,
    FalconH1Config,
    FlexOlmoConfig,
    FineGrainedFP8Config,
    Gemma4TextConfig,
    Gemma4UnifiedTextConfig,
    Glm4Config,
    GptOssConfig,
    GraniteConfig,
    GraniteMoeHybridConfig,
    GraniteMoeSWAConfig,
    GraniteSWAConfig,
    HunYuanDenseV1Config,
    HyperCLOVAXConfig,
    InternLM3Config,
    Lfm2Config,
    Lfm2MoeConfig,
    Lfm3Config,
    LlamaConfig,
    Ministral3Config,
    MellumConfig,
    MiniCPM5MoeConfig,
    MistralConfig,
    MixtralConfig,
    Mxfp4Config,
    NemotronHConfig,
    Olmo2Config,
    Olmo3Config,
    OlmoeConfig,
    OlmoHybridConfig,
    Phi3Config,
    PhimoeConfig,
    Qwen2Config,
    Qwen3_5MoeTextConfig,
    Qwen3_5TextConfig,
    Qwen3Config,
    Qwen3MoeConfig,
    Qwen3NextConfig,
    SmolLM3Config,
    YoutuConfig,
)
from transformers.integrations.mxfp4 import convert_moe_packed_tensors
from transformers.models.falcon_h1.modeling_falcon_h1 import compute_mup_vector

try:
    from transformers import BailingMoeConfig
except ImportError:  # up to version 5.27
    BailingMoeConfig = None

# Transformers refuses a hidden size that is not a multiple of the number of heads, even if
# `head_dim` is there, as in Kanana 1.5 2.1B. Its layers can have any size.
LlamaConfig.__class_validators__ = [
    check
    for check in LlamaConfig.__class_validators__
    if check.__name__ != "validate_architecture"
]
# Transformers has only Ling 2. `ling_1` does the rest.
if BailingMoeConfig:
    BailingMoeConfig.__class_validators__ = [
        check
        for check in BailingMoeConfig.__class_validators__
        if check.__name__ != "validate_architecture"
    ]


def without(sizes, name):
    return {key: value for key, value in sizes.items() if key != name}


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


GRANITE = dict(
    embedding_multiplier=3.0,
    residual_multiplier=0.4,
    attention_multiplier=0.1,
    logits_scaling=5.0,
    tie_word_embeddings=True,
)
GEMMA = dict(
    num_hidden_layers=6,
    layer_types=["sliding_attention", "full_attention"] * 3,
    sliding_window=8,
    global_head_dim=32,
    final_logit_softcapping=30.0,
    use_bidirectional_attention="vision",
    tie_word_embeddings=True,
)
WINDOW = dict(
    num_hidden_layers=3,
    layer_types=["full_attention", "sliding_attention", "full_attention"],
    sliding_window=8,
)


# What Ling 1 does without a setting for it
LING_1 = dict(
    n_group=1,
    topk_group=1,
    routed_scaling_factor=1.0,
    partial_rotary_factor=1.0,
    use_qk_norm=False,
)


AI2 = without(SIZES, "head_dim") | dict(pad_token_id=None)


def fp8(weights, parts=r"self_attn\.._proj|experts?\.|in_proj_qkvz|out_proj"):
    """Converts the attention and the experts, as Qwen does. DeepSeek uses it for more."""
    block, new = 16, {}
    for name, weight in weights.items():
        new[name] = weight
        if re.search(parts, name):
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


def fp8_codes(weight, scales):
    """Codes that fit, and what they stand for."""
    codes = (weight / scales).clamp(-448, 448).to(torch.float8_e4m3fn)
    return codes, codes.float() * scales


def compressed(kind):
    """Settings of the library `compressed-tensors`."""
    return {
        "quant_method": "compressed-tensors",
        "format": "float-quantized",
        "quantization_status": "compressed",
        "config_groups": {
            "group_0": {
                "format": "float-quantized",
                "input_activations": {"dynamic": True, "num_bits": 8, "type": "float"},
                "output_activations": None,
                "targets": ["Linear"],
                "weights": kind
                | {
                    "dynamic": False,
                    "num_bits": 8,
                    "observer": "memoryless_minmax",
                    "observer_kwargs": {},
                    "symmetric": True,
                    "type": "float",
                },
            }
        },
        "ignore": ["lm_head"],
        "sparsity_config": {},
        "transform_config": {},
        "version": "0.14.0.1",
    }


def fp8_liquid(weights):
    """The same as Liquid AI stores it."""
    weights, plain, _ = fp8(weights, r"self_attn\.\w+_proj|\.w\d\.")
    new = {name.replace("_scale_inv", "_scale"): weight for name, weight in plain.items()}
    settings = compressed({"strategy": "block", "block_structure": [16, 16]})
    return weights, new, settings


def liquid_rope(weights):
    """Changes only the settings, in `tiny`."""
    return weights, weights, None


def fp8_rows(weights):
    """Converts all layers with one scale for each row, as IBM does."""
    new = {}
    for name, weight in weights.items():
        new[name] = weight
        if re.search("proj|_linear|router", name):
            scales = torch.rand(*weight.shape[:-1], 1) * 0.004 + 0.002
            new[name], weights[name] = fp8_codes(weight, scales)
            new[name.removesuffix(".weight") + ".weight_scale"] = scales
    settings = compressed({"strategy": "channel"})
    return weights, new, settings


def fp8_whole(weights, parts="_proj"):
    """Converts all layers with one scale for each, as Mistral does."""
    new = {}
    for name, weight in weights.items():
        new[name] = weight
        if re.search(parts, name):
            scale = torch.tensor(0.004)
            new[name], weights[name] = fp8_codes(weight, scale)
            new[name + "_scale_inv"] = scale
            start = name.removesuffix("weight")
            new[start + "activation_scale"] = torch.tensor(3.0)
    settings = {
        "quant_method": "fp8",
        "activation_scheme": "static",
        "dequantize": False,
        "weight_block_size": None,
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


def nested_before(weights):
    """The same for the names that Mistral uses."""
    weights, new, settings = fp8_whole(weights)
    new = {"language_model." + name: weight for name, weight in new.items()}
    new["vision_tower.patch_conv.weight"] = torch.ones(3)
    new["multi_modal_projector.norm.weight"] = torch.ones(3)
    return weights, new, settings


def nested_gemma(weights):
    """The same for Google."""
    new = {re.sub(r"^model\.", "model.language_model.", n): w for n, w in weights.items()}
    for name in "vision_tower.norm", "audio_tower.norm", "embed_audio.projection":
        new[f"model.{name}.weight"] = torch.ones(3)
    return weights, new, None


def granite_names(weights):
    """The names that IBM uses."""
    weights, plain, settings = fp8_rows(weights)
    new = {}
    for name, weight in plain.items():
        for part, old in {"gate_up": "input", "down": "output"}.items():
            name = name.replace(f"experts.{part}_proj.weight", f"{old}_linear.weight")
            name = re.sub(f"experts.{part}_proj$", f"{old}_linear.weight", name)
        new[name.replace(".router.weight", ".router.layer.weight")] = weight
    return weights, new, settings


def nvidia_names(weights):
    """The names that NVIDIA uses."""
    plain = {}
    for name, weight in weights.items():
        name = re.sub("^model\\.", "backbone.", name)
        experts = re.fullmatch(r"(.*\.experts)\.(\w+_proj)", name)
        if not experts:
            plain[name] = weight
            continue
        for i, one in enumerate(weight):
            plain[f"{experts[1]}.{i}.{experts[2]}.weight"] = one.contiguous()
    # Attention and the narrow layers around the experts stay as they are.
    plain, new, _ = fp8_whole(plain, r"mixer\.(in|out|up|down)_proj|experts")
    for name in list(new):
        old = re.sub("scale_inv$", "scale", name).replace("activation_scale", "input_scale")
        new[old] = new.pop(name)
    for name in list(plain):
        experts = re.fullmatch(r"(.*\.experts)\.0\.(\w+_proj)\.weight", name)
        if experts:
            start, part = experts.groups()
            names = [f"{start}.{i}.{part}.weight" for i in range(6)]
            stack = [plain.pop(name) for name in names]
            plain[f"{start}.{part}"] = torch.stack(stack)
    plain = {re.sub("^backbone\\.", "model.", n): w.contiguous() for n, w in plain.items()}
    new["mtp.norm.weight"] = torch.ones(3)
    new["backbone.layers.2.mixer.k_proj.k_scale"] = torch.tensor(3.0)
    return plain, new, {"quant_algo": "FP8", "group_size": 16}


def ai2_names(weights):
    """The names that Ai2 uses."""
    norms = {"attention_layer_norm": "input_layernorm"}
    norms["feedforward_layer_norm"] = "post_attention_layernorm"
    new = {}
    for name, weight in weights.items():
        for old, norm in norms.items():
            name = name.replace(f".{old}.", f".{norm}.")
        new[name] = weight
    return weights, new, None


def tencent_names(weights):
    """One scale for each layer, as Tencent stores it."""
    weights, plain, _ = fp8_whole(weights)
    new = {}
    for name, weight in plain.items():
        name = name.replace("weight_scale_inv", "weight_scale")
        name = name.replace("activation_scale", "input_scale")
        new[name] = weight.reshape(1) if name.endswith("_scale") else weight
    settings = compressed({"strategy": "tensor"})
    settings["format"] = "naive-quantized"
    for name in "sparsity_config", "transform_config", "version", "ignore":
        del settings[name]
    settings |= {"ignored_layers": ["lm_head"], "kv_cache_scheme": None}
    group = settings["config_groups"]["group_0"]
    del group["format"], group["weights"]["symmetric"]
    return weights, new, settings


# The settings, and how the files differ from what Transformers would write
TINY = {
    "afmoe": (
        AfmoeConfig(
            **SIZES | EXPERTS | WINDOW,
            num_dense_layers=1,
            num_experts=6,
            num_shared_experts=2,
            moe_intermediate_size=32,
            route_scale=1.5,
            mup_enabled=True,
        ),
        None,
    ),
    "apertus": (
        ApertusConfig(**SIZES, pad_token_id=None),
        None,
    ),
    "arcee": (
        ArceeConfig(
            **SIZES,
            rope_parameters={
                "rope_type": "yarn",
                "rope_theta": 10000.0,
                "factor": 4.0,
                "original_max_position_embeddings": 32,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "mscale": 1.0,
            },
        ),
        None,
    ),
    "deepseek_v3": (
        DeepseekV3Config(
            **without(SIZES, "head_dim") | EXPERTS | dict(num_key_value_heads=4),
            kv_lora_rank=24,
            q_lora_rank=16,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            v_head_dim=12,
            n_routed_experts=12,
            n_group=4,
            topk_group=2,
            n_shared_experts=2,
            moe_intermediate_size=32,
            first_k_dense_replace=1,
            routed_scaling_factor=1.5,
            rms_norm_eps=1e-5,
            rope_parameters={
                "rope_type": "yarn",
                "rope_theta": 10000.0,
                "factor": 4.0,
                "original_max_position_embeddings": 32,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
            },
        ),
        lambda weights: fp8(weights, "_proj"),
    ),
    "ernie4_5": (Ernie4_5Config(**SIZES), None),
    "exaone": (
        ExaoneConfig(
            **SIZES,
            rope_parameters={
                "rope_type": "llama3",
                "rope_theta": 10000.0,
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 64,
            },
        ),
        lambda weights: (weights, weights, None),
    ),
    "exaone4": (Exaone4Config(**SIZES | WINDOW, pad_token_id=None), None),
    "falcon_h1": (
        FalconH1Config(
            **SIZES,
            mamba_n_heads=4,
            mamba_d_head=12,
            mamba_d_ssm=48,
            mamba_d_state=32,
            mamba_n_groups=2,
            mamba_rms_norm=True,
            mamba_norm_before_gate=False,
            embedding_multiplier=2.0,
            lm_head_multiplier=0.3,
            attention_in_multiplier=0.9,
            attention_out_multiplier=0.7,
            key_multiplier=0.6,
            ssm_in_multiplier=1.2,
            ssm_out_multiplier=0.4,
            ssm_multipliers=[0.5, 0.6, 0.7, 0.8, 0.9],
            mlp_multipliers=[0.8, 0.5],
        ),
        None,
    ),
    "flex_olmo": (
        FlexOlmoConfig(**AI2 | EXPERTS, num_experts=3),
        None,
    ),
    "gemma4": (
        Gemma4TextConfig(
            **SIZES | GEMMA,
            hidden_size_per_layer_input=8,
            vocab_size_per_layer_input=64,
            num_kv_shared_layers=2,
            use_double_wide_mlp=True,
            enable_moe_block=True,
            num_experts=6,
            top_k_experts=3,
            moe_intermediate_size=32,
        ),
        nested_gemma,
    ),
    "gemma4_unified": (
        Gemma4UnifiedTextConfig(
            **SIZES | GEMMA,
            hidden_size_per_layer_input=0,
            attention_k_eq_v=True,
            num_global_key_value_heads=1,
        ),
        nested_gemma,
    ),
    "glm4": (
        Glm4Config(
            **SIZES,
            attention_bias=True,
            pad_token_id=None,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
            },
        ),
        None,
    ),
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
    "granite": (GraniteConfig(**without(SIZES, "head_dim") | GRANITE), None),
    "granite_swa": (
        GraniteSWAConfig(**without(SIZES, "head_dim") | GRANITE | WINDOW),
        None,
    ),
    "granitemoe_swa": (
        GraniteMoeSWAConfig(
            **without(SIZES, "head_dim") | GRANITE | EXPERTS | WINDOW,
            num_local_experts=6,
            shared_intermediate_size=40,
        ),
        None,
    ),
    "granitemoehybrid": (
        GraniteMoeHybridConfig(
            **without(SIZES, "head_dim") | GRANITE | EXPERTS,
            layer_types=["linear_attention", "full_attention", "linear_attention"],
            position_embedding_type=None,
            num_local_experts=6,
            shared_intermediate_size=40,
            mamba_n_heads=4,
            mamba_d_head=16,
            mamba_d_state=32,
            mamba_expand=2,
        ),
        granite_names,
    ),
    "hunyuan_v1_dense": (
        HunYuanDenseV1Config(
            **SIZES,
            rope_parameters={
                "rope_type": "dynamic",
                "rope_theta": 10000.0,
                "alpha": 1000.0,
                "factor": 1.0,
            },
        ),
        tencent_names,
    ),
    "hyperclovax": (
        HyperCLOVAXConfig(
            **SIZES | GRANITE | dict(logits_scaling=0.2, tie_word_embeddings=False)
        ),
        None,
    ),
    "internlm3": (
        InternLM3Config(
            **SIZES,
            rope_parameters={
                "rope_type": "dynamic",
                "rope_theta": 10000.0,
                "factor": 6.0,
            },
        ),
        None,
    ),
    "lfm2": (
        Lfm2Config(
            **without(SIZES, "head_dim"),
            layer_types=["conv", "full_attention"],
            block_auto_adjust_ff_dim=True,
            block_ffn_dim_multiplier=1.5,
            block_multiple_of=16,
        ),
        None,
    ),
    "lfm2_moe": (
        Lfm2MoeConfig(
            **without(SIZES, "head_dim") | EXPERTS,
            layer_types=["conv", "full_attention", "conv"],
            num_dense_layers=1,
            num_experts=6,
            moe_intermediate_size=32,
            routed_scaling_factor=1.5,
        ),
        fp8_liquid,
    ),
    "lfm3": (
        Lfm3Config(
            **SIZES | dict(num_hidden_layers=4, sliding_window=8),
            pad_token_id=None,
            layer_types=["conv", "full_attention", "conv", "sliding_attention"],
            rope_parameters={
                "full_attention": {
                    "rope_type": "proportional",
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.5,
                },
                "sliding_attention": {"rope_type": "default", "rope_theta": 100.0},
            },
        ),
        liquid_rope,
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
    "mellum": (
        MellumConfig(
            **SIZES | EXPERTS | WINDOW,
            num_experts=6,
            moe_intermediate_size=32,
            norm_topk_prob=True,
            mlp_layer_types=["sparse", "dense", "sparse"],
            rope_parameters={
                "full_attention": {
                    "rope_type": "yarn",
                    "rope_theta": 10000.0,
                    "factor": 4.0,
                    "original_max_position_embeddings": 32,
                    "beta_fast": 32.0,
                    "beta_slow": 1.0,
                },
                "sliding_attention": {"rope_type": "default", "rope_theta": 100.0},
            },
        ),
        None,
    ),
    "minicpm5_moe": (
        MiniCPM5MoeConfig(
            **SIZES | EXPERTS,
            pad_token_id=None,
            n_routed_experts=6,
            n_shared_experts=2,
            moe_intermediate_size=32,
            routed_scaling_factor=1.5,
        ),
        None,
    ),
    "ministral3": (
        Ministral3Config(
            **SIZES,
            rope_parameters={
                "rope_type": "yarn",
                "rope_theta": 10000.0,
                "factor": 4.0,
                "original_max_position_embeddings": 16,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
                "llama_4_scaling_beta": 0.5,
            },
        ),
        nested_before,
    ),
    "mistral": (MistralConfig(**SIZES, sliding_window=None), nested_before),
    "mixtral": (
        MixtralConfig(
            **SIZES | EXPERTS,
            num_local_experts=6,
            sliding_window=None,
        ),
        None,
    ),
    "nemotron_h": (
        NemotronHConfig(
            **without(SIZES | EXPERTS, "num_hidden_layers"),
            layers_block_type=[
                "linear_attention",
                "moe",
                "full_attention",
                "mlp",
                "linear_attention",
            ],
            mamba_num_heads=4,
            mamba_head_dim=16,
            ssm_state_size=32,
            n_groups=2,
            n_routed_experts=6,
            moe_intermediate_size=32,
            moe_shared_expert_intermediate_size=40,
            moe_latent_size=24,
            routed_scaling_factor=2.5,
        ),
        nvidia_names,
    ),
    "olmo2": (Olmo2Config(**AI2), None),
    "olmo3": (
        Olmo3Config(
            **AI2 | WINDOW,
            rope_parameters={
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                "full_attention": {
                    "rope_type": "yarn",
                    "rope_theta": 10000.0,
                    "factor": 4.0,
                    "original_max_position_embeddings": 16,
                    "attention_factor": 1.2,
                    "beta_fast": 32.0,
                    "beta_slow": 1.0,
                },
            },
        ),
        None,
    ),
    "olmo_hybrid": (
        OlmoHybridConfig(
            **AI2
            | without(LINEAR | dict(linear_num_key_heads=4), "rope_parameters"),
            rope_parameters={"rope_theta": None},
        ),
        ai2_names,
    ),
    "olmoe": (
        OlmoeConfig(**AI2 | EXPERTS, num_experts=6),
        None,
    ),
    "phi3": (
        Phi3Config(
            **without(SIZES, "head_dim"),
            pad_token_id=None,
            original_max_position_embeddings=16,
            rope_parameters={
                "rope_type": "longrope",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.75,
                "original_max_position_embeddings": 16,
                "long_factor": [1.0, 1.5, 3.0],
                "short_factor": [1.0, 1.1, 1.2],
            },
        ),
        None,
    ),
    "phimoe": (
        PhimoeConfig(
            **without(SIZES, "head_dim"),
            num_experts_per_tok=2,
            num_local_experts=6,
            attention_bias=True,
            lm_head_bias=True,
            sliding_window=8,
            router_jitter_noise=0.3,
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
    "smollm3": (
        SmolLM3Config(
            **without(SIZES, "head_dim") | dict(num_hidden_layers=4),
            pad_token_id=None,
        ),
        None,
    ),
    "youtu": (
        YoutuConfig(
            **without(SIZES, "head_dim") | dict(num_key_value_heads=4),
            kv_lora_rank=24,
            q_lora_rank=16,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            v_head_dim=12,
        ),
        None,
    ),
}


if BailingMoeConfig:
    LING = SIZES | EXPERTS | dict(
        n_routed_experts=12,
        n_shared_experts=2,
        moe_intermediate_size=32,
        pad_token_id=None,
    )
    TINY["bailing_moe"] = (
        BailingMoeConfig(
            **LING,
            n_group=4,
            topk_group=2,
            first_k_dense_replace=1,
            routed_scaling_factor=1.5,
        ),
        None,
    )
    TINY["bailing_moe_1"] = (
        BailingMoeConfig(
            **LING | LING_1 | dict(head_dim=8), first_k_dense_replace=0, norm_head=True
        ),
        None,
    )


def ling_settings(config):
    """The names that Ant Group uses."""
    rope = config.pop("rope_parameters")
    config["rope_theta"] = rope["rope_theta"]
    names = {
        "attention_bias": "use_qkv_bias",
        "n_routed_experts": "num_experts",
        "n_shared_experts": "num_shared_experts",
    }
    for name, new in names.items():
        if name in config:
            config[new] = config.pop(name)
    if config["use_qk_norm"]:
        config["score_function"] = "sigmoid"
        config["partial_rotary_factor"] = rope["partial_rotary_factor"]
        return config
    return {name: value for name, value in config.items() if name not in [*LING_1, "head_dim"]}


def ling_1(model):
    """Changes Ling 2 to Ling 1, which chooses experts with a `softmax`. This follows the code
    that Ant Group published with the model."""

    def choose(self, x):
        scores = x.view(-1, x.shape[-1]).float() @ self.weight.float().T
        shares, experts = scores.softmax(-1).topk(self.top_k, dim=-1)
        return scores, shares / shares.sum(-1, keepdim=True), experts

    for part in model.modules():
        if type(part).__name__.endswith("TopkRouter"):
            part.forward = MethodType(choose, part)
    long_head(model)
    return model


def long_head(model):
    """Ling-lite makes each column of the head one long."""
    if getattr(model.config, "norm_head", False):
        weight = model.lm_head.weight.data
        long = weight.float().norm(dim=0, keepdim=True).clamp(min=1e-7)
        model.lm_head.weight.data = (weight.float() / long).to(weight.dtype)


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
            for name, weight in model.named_buffers():
                if name.endswith(("layer_scalar", "score_correction_bias", "expert_bias")):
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
            # Newer versions of Transformers write this in another way than Google.
            for sizes in config.pop("per_layer_config", {}).values():
                config["global_head_dim"] = sizes["head_dim"]
                config["num_global_key_value_heads"] = sizes.get("num_key_value_heads")
            if config["model_type"] == "lfm3":
                config["rope_parameters"]["full_attention"]["rope_type"] = "default"
            if any("vision" in name or "visual" in name for name in new):
                kind = config["model_type"].removesuffix("_text")
                config = {
                    "model_type": kind,
                    "text_config": config,
                    "vision_config": {"model_type": kind, "depth": 1},
                    "image_token_id": 60,
                    "tie_word_embeddings": config["tie_word_embeddings"],
                }
            if settings and "quant_method" not in settings:
                # NVIDIA has them in another file.
                settings = {"producer": {"name": "modelopt"}, "quantization": settings}
                other = folder / "hf_quant_config.json"
                other.write_text(json.dumps(settings, indent=2) + "\n")
            elif settings:
                config["quantization_config"] = settings
            (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        if model.config.model_type == "bailing_moe":
            file = folder / "config.json"
            config = ling_settings(json.loads(file.read_text()))
            file.write_text(json.dumps(config, indent=2) + "\n")
            if not model.config.use_qk_norm:
                ling_1(model)
                file = folder / "model.safetensors"
                weights = load_file(file)
                weights = {key: weights[key] for key in weights if "expert_bias" not in key}
                save_file(weights, file, {"format": "pt"})
        tokens = torch.randint(0, SIZES["vocab_size"], (40,))
        found = {"tokens": tokens.int(), "scores": scores(model, tokens)}
        save_file(found, folder / "expected.data")


# How Kimi and Moonlight cut text into words. Their files say it only in Python code, which
# does not run here.
KIMI = (
    r"[\p{Han}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def read_tokens(folder, text):
    text = Path(text).read_text()
    file = Path(folder, "tiktoken.model")
    if file.exists():
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe

        ranks = load_tiktoken_bpe(str(file))
        encoding = tiktoken.Encoding("kimi", pat_str=KIMI, mergeable_ranks=ranks, special_tokens={})
        return encoding.encode(text)
    file = Path(folder, "tokenizer.model")
    if file.exists() and not Path(folder, "tokenizer.json").exists():
        # Transformers cannot read all of these.
        from sentencepiece import SentencePieceProcessor

        return SentencePieceProcessor(model_file=str(file)).encode(text, add_bos=True)
    tokenizer = AutoTokenizer.from_pretrained(folder, config=open_config(folder))
    return tokenizer(text).input_ids


def real(folder, text, out):
    tokens = read_tokens(folder, text)
    tokens = torch.tensor(tokens)
    found = {"tokens": tokens.int()}
    # Small codes become plain values, so that nothing else is rounded.
    settings = getattr(AutoConfig.from_pretrained(folder), "quantization_config", None)
    kinds = {"fp8": FineGrainedFP8Config, "mxfp4": Mxfp4Config}
    plain = kinds[settings["quant_method"]](dequantize=True) if settings else None
    for name in "float32", "bfloat16":
        model = AutoModelForCausalLM.from_pretrained(
            folder,
            config=open_config(folder),
            dtype=getattr(torch, name),
            attn_implementation="eager",
            experts_implementation="eager",
            quantization_config=plain,
            device_map="auto",  # what does not fit on the GPU stays on the CPU
        )
        if model.config.model_type == "bailing_moe" and not model.config.use_qk_norm:
            ling_1(model)
        found[name] = scores(model.eval(), tokens)
        del model
    save_file(found, out)


def open_config(folder):
    settings = json.loads(Path(folder, "config.json").read_text())
    if settings["model_type"] == "bailing_moe" and "score_function" not in settings:
        settings["head_dim"] = settings["hidden_size"] // settings["num_attention_heads"]
        settings |= LING_1
        config = AutoConfig.for_model(**settings)
    elif settings.get("routed_scaling_factor") == 1:
        # Transformers does not accept this as a whole number.
        settings["routed_scaling_factor"] = 1.0
        config = AutoConfig.for_model(**settings)
    else:
        config = AutoConfig.from_pretrained(folder)
    if config.model_type == "lfm3":
        # Transformers 5.27 turns the whole of each key here. In Liquid AI's own code, the
        # setting for a part of it counts. Transformers has that under another name.
        rope = config.rope_parameters["full_attention"]
        if rope.get("partial_rotary_factor", 1.0) < 1.0:
            rope["rope_type"] = "proportional"
    return config


def common(name):
    """The name that Transformers uses for a weight."""
    name = re.sub(r"^model\.language_model\.", "model.", name)
    name = re.sub(r"^language_model\.", "", name)
    name = re.sub(r"^backbone\.", "model.", name)
    for part, new in {"input": "gate_up", "output": "down"}.items():
        old = f"block_sparse_moe.{part}_linear.weight"
        name = name.replace(old, f"block_sparse_moe.experts.{new}_proj")
    # Ling
    ling = {
        "dense": "o_proj",
        "query_key_value": "query_key_value",
        "query_layernorm": "q_norm",
        "key_layernorm": "k_norm",
    }
    for old, new in ling.items():
        name = name.replace(f".attention.{old}.", f".self_attn.{new}.")
    name = name.replace("model.word_embeddings.", "model.embed_tokens.")
    name = name.replace(".mlp.gate.expert_bias", ".mlp.gate.e_score_correction_bias")
    # Mixtral
    name = re.sub(r"\.block_sparse_moe\.(gate\.|experts\.\d)", r".mlp.\1", name)
    return name.replace(".router.layer.", ".router.")


class Stack:
    """The weights of all experts of a layer. Each is only there while it is used,
    because all of them in `F32` can be too large for the memory."""

    def __init__(self, read):
        self.read = read

    def __getitem__(self, expert):
        return self.read(int(expert)).float()


def layers(folder, text, out, device="cuda"):
    """The same as `real` for models that are too large for the memory. Each layer is
    only there while it runs. For plain weights and FP8."""
    tokens = read_tokens(folder, text)
    tokens = torch.tensor(tokens)
    found = {"tokens": tokens.int()}
    config = open_config(folder)
    config = getattr(config, "text_config", None) or config
    files = [safe_open(file, "pt") for file in sorted(Path(folder).glob("*.safetensors"))]
    where = {
        common(name): (file, name)
        for file in files
        for name in file.keys()
    }

    def read(name):
        file, stored = where[name]
        weight = file.get_tensor(stored).to(device)
        scales = [name + end for end in ("_scale", "_scale_inv") if name + end in where]
        if not scales:
            return weight
        scales = read(scales[0]).float()
        if scales.dim() == 0 or scales.shape[-1] == 1:
            return weight.float() * scales  # one for each row or each matrix
        assert all(-(-size // 128) == n for size, n in zip(weight.shape, scales.shape))
        wide = scales.repeat_interleave(128, 0).repeat_interleave(128, 1)
        return weight.float() * wide[: weight.shape[0], : weight.shape[1]]

    def expert(name, i):
        """Transformers has all experts of a layer in one weight."""
        start, part = name.rsplit(".", 1)
        assert start.endswith(".experts"), name
        parts = {"gate_up_proj": ["gate_proj", "up_proj"]}.get(part, [part])
        if f"{start}.0.w1.weight" in where:
            parts = {"gate_up_proj": ["w1", "w3"], "down_proj": ["w2"]}[part]
        return torch.cat([read(f"{start}.{i}.{part}.weight") for part in parts])

    def fill(module, prefix, dtype):
        for name, part in module.named_modules():
            first = f"{prefix}{name}.0.down_proj.weight_scale_inv"
            if first in where and dtype == torch.float32:
                for weight in "gate_up_proj", "down_proj":
                    del part._parameters[weight]
                    stack = Stack(partial(expert, f"{prefix}{name}.{weight}"))
                    setattr(part, weight, stack)
        module.to_empty(device=device)
        # Fixed numbers that are not in the files
        for part in module.modules():
            if hasattr(part, "scalar_embed_scale"):
                part.embed_scale.fill_(part.scalar_embed_scale)
            if hasattr(part, "mup_vector"):
                part.mup_vector.copy_(compute_mup_vector(config))
        weights = [*module.named_parameters()]
        weights += [pair for pair in module.named_buffers() if prefix + pair[0] in where]
        for name, target in weights:
            name = prefix + name
            if name not in where:  # MiniCPM5
                name = name.replace(".q_gate_proj.", ".q_proj.")
            joined = re.sub(r"\.[qkv]_proj\.", ".query_key_value.", name)
            if name in where:
                pairs = [(target.data, read(name))]
            elif joined in where:  # Ling has the three in one weight, one below the other
                rows = len(target)
                weight = read(joined)
                first = {"q": 0, "k": len(weight) - 2 * rows, "v": len(weight) - rows}
                first = first[name.split("_proj")[0][-1]]
                pairs = [(target.data, weight[first : first + rows])]
            else:
                pairs = ((to, expert(name, i)) for i, to in enumerate(target.data))
            for to, weight in pairs:
                assert to.shape == weight.shape, name
                to.copy_(weight)

    def empty(layer, *_):
        for part in layer.modules():
            if isinstance(getattr(part, "down_proj", None), Stack):
                part.gate_up_proj = part.down_proj = None
        layer.to("meta")

    for kind in "float32", "bfloat16":
        dtype = getattr(torch, kind)
        options = dict(
            dtype=dtype,
            attn_implementation="eager",
            experts_implementation="eager",
        )
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(config, **options).eval()
        if config.model_type == "bailing_moe" and not config.use_qk_norm:
            ling_1(model)
        for place, rope in list(model.model.named_modules()):
            if type(rope).__name__.endswith("RotaryEmbedding"):
                model.model.set_submodule(place, type(rope)(config=rope.config).to(device))
        for name, part in model.model.named_children():
            if name != "layers" and not name.startswith("rotary_emb"):
                fill(part, f"model.{name}.", dtype)
        head = "lm_head." if "lm_head.weight" in where else "model.embed_tokens."
        fill(model.lm_head, head, dtype)
        long_head(model)  # again, because the weights are only there now
        for i, layer in enumerate(model.model.layers):
            prefix = f"model.layers.{i}."
            before = lambda layer, _, prefix=prefix: fill(layer, prefix, dtype)
            layer.register_forward_pre_hook(before)
            layer.register_forward_hook(empty)
        with torch.inference_mode():
            found[kind] = model(tokens[None].to(device), use_cache=False).logits[0].float().cpu()
        del model
    save_file(found, out)


if __name__ == "__main__":
    kinds = {"tiny": tiny, "real": real, "layers": layers}
    kinds[sys.argv[1]](*sys.argv[2:])
