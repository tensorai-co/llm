"""Writes the scores that Transformers gives, for the tests to compare with.

    python tests/reference.py tiny [MODEL..]          # tests/data
    python tests/reference.py real FOLDER TEXT OUT    # a published model
    python tests/reference.py layers FOLDER TEXT OUT  # one that is larger than the memory
    python tests/reference.py exact FOLDER TEXT OUT [layers]  # in 64 bits

Needs torch, transformers and safetensors. Ling needs a newer version of transformers than
5.27.
"""

import copy
import importlib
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
    Apertus1p5TextConfig,
    ApertusConfig,
    ArceeConfig,
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForMultimodalLM,
    AutoTokenizer,
    BailingHybridConfig,
    BitNetConfig,
    Cohere2Config,
    Cohere2MoeConfig,
    DeepseekV3Config,
    Ernie4_5Config,
    Ernie4_5_MoeConfig,
    Exaone4Config,
    ExaoneConfig,
    FalconH1Config,
    FineGrainedFP8Config,
    FlexOlmoConfig,
    FlintConfig,
    Gemma3TextConfig,
    Gemma3nTextConfig,
    Gemma4TextConfig,
    Gemma4UnifiedTextConfig,
    Glm4Config,
    Glm4MoeLiteConfig,
    GptOssConfig,
    GraniteConfig,
    GraniteMoeHybridConfig,
    GraniteMoeSWAConfig,
    GraniteSWAConfig,
    HrmTextConfig,
    HunYuanDenseV1Config,
    HunYuanMoEV1Config,
    HyperCLOVAXConfig,
    Inkling2LoopTextConfig,
    InternLM3Config,
    JambaConfig,
    KimiLinearConfig,
    LagunaConfig,
    Lfm2Config,
    Lfm2MoeConfig,
    Lfm3Config,
    LlamaConfig,
    MellumConfig,
    MiniCPM5MoeConfig,
    Ministral3Config,
    MistralConfig,
    MixtralConfig,
    MuseGlimmerTextConfig,
    Mxfp4Config,
    NemotronHConfig,
    Olmo2Config,
    Olmo3Config,
    OlmoHybridConfig,
    OlmoeConfig,
    Param2MoeConfig,
    Phi3Config,
    PhimoeConfig,
    Qwen2Config,
    Qwen3Config,
    Qwen3MoeConfig,
    Qwen3NextConfig,
    Qwen4MoeTextConfig,
    Qwen3_5MoeTextConfig,
    Qwen3_5TextConfig,
    SeedOssConfig,
    SmolLM3Config,
    YoutuConfig,
)
from transformers import core_model_loading as loading
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.integrations.mxfp4 import convert_moe_packed_tensors
from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
from transformers.models.inkling2_loop import modeling_inkling2_loop as inkling_model
from transformers.models.falcon_h1.modeling_falcon_h1 import compute_mup_vector
from transformers.models.muse_glimmer import modeling_muse_glimmer as muse
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron

try:
    from transformers import BailingMoeConfig
except ImportError:  # up to version 5.27
    BailingMoeConfig = None
try:
    from transformers import DoryConfig
except ImportError:
    DoryConfig = None
try:
    from transformers import ZayaConfig
except ImportError:
    ZayaConfig = None
try:
    from transformers import Bienenelfe1Config, Kolibri1_1Config, Kolibri1Config
except ImportError:
    Bienenelfe1Config = None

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


class MuseText(muse.MuseGlimmerPreTrainedModel):
    """Only the text part of Muse Glimmer, which Transformers has no class for"""

    config: MuseGlimmerTextConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = muse.MuseGlimmerTextModel(config)
        self.lm_head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def forward(self, input_ids, **options):
        options.pop("logits_to_keep", None)
        rows = self.model(input_ids, **options).last_hidden_state
        scores = self.lm_head(rows) * self.config.output_multiplier
        limit = self.config.final_logit_softcapping
        return CausalLMOutputWithPast(logits=torch.tanh(scores / limit) * limit)


AutoModelForCausalLM.register(MuseGlimmerTextConfig, MuseText, exist_ok=True)


class PuzzleConfig(NemotronHConfig):
    model_type = "nemotron_h_puzzle"
    block_configs: list | None = None


class PuzzleBlock(nemotron.NemotronHBlock):
    """A layer with settings of its own, as in the files of NVIDIA"""

    def __init__(self, config, layer_idx):
        blocks = getattr(config, "block_configs", None)
        if blocks:
            config = copy.copy(config)
            for name, value in blocks[layer_idx].items():
                if name != "block_type":
                    setattr(config, name, value)
        super().__init__(config, layer_idx)


class Puzzle(nemotron.NemotronHForCausalLM):
    config: PuzzleConfig


nemotron.NemotronHBlock = PuzzleBlock
AutoConfig.register("nemotron_h_puzzle", PuzzleConfig, exist_ok=True)
AutoModelForCausalLM.register(PuzzleConfig, Puzzle, exist_ok=True)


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


def fp8(weights, parts=r"self_attn\.._proj|experts?\.|in_proj_qkvz|out_proj", powers=False):
    """Converts the attention and the experts, as Qwen does. DeepSeek uses it for more. With
    `powers`, all scales are powers of two, which take one byte."""
    block, new = 16, {}
    for name, weight in weights.items():
        new[name] = weight
        if re.search(parts, name):
            rows, columns = weight.shape
            shape = (-(-rows // block), -(-columns // block))
            scales = torch.rand(shape) * 0.004 + 0.002
            if powers:
                scales = scales.log2().round().exp2()
            wide = scales.repeat_interleave(block, 0).repeat_interleave(block, 1)
            # 448 is the largest value. Anything above would become NaN.
            codes = (weight / wide[:rows, :columns]).clamp(-448, 448)
            codes = codes.to(torch.float8_e4m3fn)
            new[name] = codes
            new[name + "_scale_inv"] = scales.to(torch.float8_e8m0fnu) if powers else scales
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


def flint(weights):
    """The name that Recursive uses."""
    new = {name.replace(".sinks", ".softmax_offset"): part for name, part in weights.items()}
    return weights, new, None


def kimi(weights):
    """Transformers writes another name than Moonshot AI for layers without experts."""
    plain = re.compile(r"block_sparse_moe\.(\w+_proj)")
    return weights, {plain.sub(r"mlp.\1", name): part for name, part in weights.items()}, None


def qwen4(weights):
    """Experts in FP8, and the table for groups of tokens too, with one scale."""
    weights, new, settings = fp8(weights, r"experts\.\d")
    table = ".ngram_embedding."
    scales = {}
    for name in [name for name in new if table in name]:
        start = name.split(table)[0] + table
        scale = scales.setdefault(start, torch.tensor([0.004 + 0.001 * len(scales)]))
        new[name], weights[name] = fp8_codes(new[name], scale)
    new |= {start + "weight_scale": scale for start, scale in scales.items()}
    new = {re.sub(r"^model\.", "model.language_model.", n): w for n, w in new.items()}
    new["model.visual.patch_embed.proj.bias"] = torch.ones(3)
    new["mtp.norm.weight"] = torch.ones(3)
    settings["modules_to_not_convert"] = str(settings["modules_to_not_convert"])
    settings["modules_to_convert"] = ["ple.ple_embedding.ngram_embedding"]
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


def ling_3(weights):
    """The names that Ant Group uses. Transformers has one name for both kinds of layers."""
    linear = {name.split("o_norm.")[0] for name in weights if "o_norm." in name}

    def rename(name):
        start, dense, end = name.partition("dense.")
        return f"{start}o_proj.{end}" if dense and start in linear else name

    return {rename(name): weight for name, weight in weights.items()}


def ling_3_fp8(weights):
    """Ant Group leaves out `b_proj`, and most of the attention in each last layer of a group."""
    parts = r"\.[02]\.attention\.g_proj|attention\.([qkvf]_proj|dense)|mlp\..*_proj"
    weights, new, settings = fp8(weights, parts, powers=True)
    return weights, ling_3(new), settings | {"scale_fmt": "ue8m0"}


def signs(weights, multiplies=False):
    """Only -1, 0 and 1, with four of them in each byte, as BitNet and Falcon-E have them."""
    new = {}
    for name, weight in weights.items():
        new[name] = weight
        if "_proj" in name:
            codes = torch.randint(-1, 2, weight.shape)
            four = (codes + 1).to(torch.uint8).chunk(4)
            new[name] = four[0] | four[1] << 2 | four[2] << 4 | four[3] << 6
            scale = torch.rand(1) * 0.2 + 0.2
            new[name.replace("weight", "weight_scale")] = scale if multiplies else 1 / scale
            weights[name] = codes * scale
    settings = {"quant_method": "bitnet"}
    if multiplies:
        settings |= {"linear_class": "autobitlinear", "quantization_mode": "offline"}
    else:
        settings["modules_to_not_convert"] = ["lm_head"]
    return weights, new, settings


def dory_names(weights):
    """Gives the weights the names from NVIDIA, where both parts of a layer count."""
    new = {}
    for name, weight in weights.items():
        name = name.replace("model.embed_tokens", "backbone.embeddings")
        if found := re.fullmatch(r"(?:model|backbone)\.layers\.(\d+)\.(.+)", name):
            layer, part = 2 * int(found[1]), found[2]
            if part.startswith("self_attn."):
                part = "mixer." + part.removeprefix("self_attn.").replace("gate_proj", "g_proj")
            elif part.startswith("mlp."):
                layer, part = layer + 1, "mixer." + part.removeprefix("mlp.")
            elif part == "lambda_1":
                part = "attn_alpha"
            else:
                layer, part = layer + 1, "mlp_alpha"
            name = f"backbone.layers.{layer}.{part}"
        new[name] = weight
    return weights, new, None


def round_inputs(model):
    """What Transformers does in each layer that has weights from `signs`."""

    def rounded(_, inputs):
        scale = 127 / inputs[0].abs().amax(-1, keepdim=True).clamp(min=1e-5)
        return ((inputs[0] * scale).round() / scale, *inputs[1:])

    for name, layer in model.named_modules():
        if name.endswith("_proj"):
            layer.register_forward_pre_hook(rounded)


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


def inkling(weights):
    """NVFP4 for the experts of all layers but the last, which has MXFP8. Each expert has one
    more factor in NVFP4."""
    weights, new = dict(weights), {}
    steps = torch.tensor([0.0, 0.5, 1, 1.5, 2, 3, 4, 6])
    last = max(int(name.split(".")[3]) for name in weights if ".layers." in name)
    for name, weight in weights.items():
        if ".experts." not in name:
            new[name] = weight
            continue
        count, rows, columns = weight.shape
        is_small = f".layers.{last}." not in name
        blocks = weight.reshape(count, rows, -1, 16 if is_small else 32)
        most = blocks.abs().amax(-1)
        if is_small:
            whole = weight.abs().amax((1, 2))
            factor = whole / 2688  # so that the largest scale is the largest FP8 number
            scale = (most / 6 / factor[:, None, None]).to(torch.float8_e4m3fn)
            by = (scale.float() * factor[:, None, None])[..., None]
            code = ((blocks / by).abs()[..., None] - steps).abs().argmin(-1)
            weights[name] = (steps[code] * blocks.sign() * by).reshape(weight.shape)
            code = (code + 8 * (blocks < 0)).reshape(count, rows, -1).to(torch.uint8)
            new[name] = code[..., ::2] | code[..., 1::2] << 4
            new[name + "_amax"] = whole
            new[name + "_outer_scale_denominator"] = torch.tensor([2688.0])
        else:
            power = (most / 448).log2().ceil()
            code = (blocks / power.exp2()[..., None]).to(torch.float8_e4m3fn)
            weights[name] = (code.float() * power.exp2()[..., None]).reshape(weight.shape)
            new[name] = code.reshape(weight.shape)
            scale = (power + 127).to(torch.uint8)
        new[name + "_scale"] = scale
    new["model.visual.proj_in.weight"] = torch.ones(3)
    return weights, new, None


def inkling_settings(config):
    """The settings in the form that Thinking Machines uses."""
    names = {
        "max_position_embeddings": "model_max_length",
        "conv_kernel_size": "sconv_kernel_size",
        "moe_intermediate_size": "intermediate_size",
    }
    kept = (
        "hidden_size", "num_hidden_layers", "vocab_size", "num_attention_heads",
        "num_key_value_heads", "head_dim", "d_rel", "rel_extent", "log_scaling_n_floor",
        "log_scaling_alpha", "rms_norm_eps", "qk_l2_clip_threshold", "rel_l2_clip_threshold",
        "unpadded_vocab_size", "final_logit_softcapping", "swa_head_dim",
        "swa_num_attention_heads", "swa_num_key_value_heads", "sliding_window_size",
        "n_layers_per_attn_res_block", "n_routed_experts", "num_experts_per_tok",
        "mlp_gate_softcap", "mlp_up_softcap", "route_scale", *names,
    )
    types = config["layer_types"]
    text = {names.get(name, name): config[name] for name in kept} | dict(
        model_type="inkling2_loop_text",
        local_layer_ids=[i for i, kind in enumerate(types) if kind == "hybrid_sliding"],
        q_bias=False,
        o_bias=False,
        use_value_norm_no_gamma=True,
        attn_res_normalize_values=True,
        n_shared_experts=0,
        use_gate_bias=True,
        loop_config=dict(
            core_start=config["loop_layer_index_start"],
            core_end=config["loop_layer_index_end"],
            num_passes=config["loop_num_passes"],
            gate_rank=config["loop_gate_rank"],
            is_varloop=False,
        ),
    )
    return {
        "model_type": "inkling2_loop",
        "text_config": text,
        "vision_config": {"num_hidden_layers": 1},
        "mtp_config": {"num_hidden_layers": 1},
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
    }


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


def tencent_scales(weights):
    """The same as `tencent_names`, for the files of the model with experts."""
    weights, new, _ = tencent_names(weights)
    kind = {"quant_method": "fp8", "activation_scheme": "static"}
    return weights, new, kind | {"ignored_layers": ["lm_head"]}


# The settings, and how the files differ from what Transformers would write
LING_3 = BailingHybridConfig(
    **without(SIZES, "head_dim") | EXPERTS | dict(num_key_value_heads=4),
    head_dim=32,
    kv_lora_rank=24,
    q_lora_rank=16,
    qk_nope_head_dim=16,
    qk_rope_head_dim=8,
    v_head_dim=12,
    num_experts=12,
    n_group=4,
    topk_group=2,
    num_shared_experts=2,
    moe_intermediate_size=32,
    first_k_dense_replace=1,
    routed_scaling_factor=1.5,
    layer_group_size=2,
    num_nextn_predict_layers=0,
    rope_theta=10000.0,
    pad_token_id=None,
)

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
    "apertus1p5": (
        Apertus1p5TextConfig(
            **SIZES | dict(vocab_size=80), output_vocab_size=64, pad_token_id=None
        ),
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
    "cohere2": (
        Cohere2Config(
            **without(SIZES, "head_dim") | WINDOW,
            bos_token_id=None,
            eos_token_id=None,
            logit_scale=0.25,
        ),
        None,
    ),
    "cohere2_moe": (
        Cohere2MoeConfig(
            **SIZES | EXPERTS | WINDOW,
            num_experts=6,
            mlp_layer_types=["dense", "sparse", "sparse"],
            prefix_dense_intermediate_size=40,
            expert_selection_fn="sigmoid",
            norm_topk_prob=False,
            rms_norm_eps=1e-6,
            logit_scale=0.5,
            pad_token_id=None,
        ),
        None,
    ),
    "cohere2_moe_shared": (
        Cohere2MoeConfig(
            **SIZES | EXPERTS | WINDOW,
            num_experts=6,
            num_shared_experts=2,
            expert_selection_fn="sigmoid",
            logit_scale=0.5,
            pad_token_id=None,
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
    "ernie4_5_moe": (
        Ernie4_5_MoeConfig(
            **without(SIZES, "head_dim") | dict(num_hidden_layers=3),
            moe_intermediate_size=32,
            moe_k=3,
            moe_num_experts=6,
            moe_num_shared_experts=2,
            moe_layer_start_index=1,
            moe_layer_end_index=-1,
        ),
        None,
    ),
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
    "exaone4_5": (Exaone4Config(**SIZES | WINDOW, pad_token_id=None), None),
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
    "gemma3": (
        Gemma3TextConfig(
            **SIZES
            | WINDOW
            | dict(
                final_logit_softcapping=30.0,
                query_pre_attn_scalar=20,
                rope_parameters={
                    "full_attention": {
                        "rope_type": "linear",
                        "rope_theta": 10000.0,
                        "factor": 8.0,
                    },
                    "sliding_attention": {"rope_type": "default", "rope_theta": 100.0},
                },
            ),
        ),
        None,
    ),
    "gemma3n": (
        Gemma3nTextConfig(
            **SIZES
            | WINDOW
            | dict(
                activation_sparsity_pattern=[0.9, 0.0, 0.0, 0.5, 0.0, 0.0],
                altup_num_inputs=3,
                hidden_size_per_layer_input=8,
                laurel_rank=8,
                layer_types=["sliding_attention", "full_attention"] * 3,
                num_hidden_layers=6,
                num_kv_shared_layers=2,
                vocab_size=80,
                vocab_size_per_layer_input=64,
            ),
        ),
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
    "gravity_moe": (
        DeepseekV3Config(
            **without(SIZES, "head_dim") | EXPERTS | dict(num_key_value_heads=4),
            kv_lora_rank=24,
            q_lora_rank=None,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            v_head_dim=12,
            n_routed_experts=6,
            n_group=1,
            topk_group=1,
            n_shared_experts=1,
            moe_intermediate_size=32,
            first_k_dense_replace=1,
            routed_scaling_factor=1.5,
        ),
        None,
    ),
    "glm4_moe_lite": (
        Glm4MoeLiteConfig(
            **without(SIZES, "head_dim") | EXPERTS | dict(num_key_value_heads=4),
            kv_lora_rank=24,
            q_lora_rank=20,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            v_head_dim=12,
            n_routed_experts=6,
            n_shared_experts=1,
            moe_intermediate_size=32,
            first_k_dense_replace=1,
            routed_scaling_factor=1.8,
            pad_token_id=None,
        ),
        None,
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
    "hunyuan_v1_moe": (
        HunYuanMoEV1Config(
            **SIZES | dict(num_hidden_layers=3),
            num_experts=6,
            moe_topk=3,
            tie_word_embeddings=True,
            rope_parameters={
                "rope_type": "dynamic",
                "rope_theta": 10000.0,
                "alpha": 1000.0,
                "factor": 1.0,
            },
        ),
        tencent_scales,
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
    "jamba": (
        JambaConfig(
            **SIZES | dict(num_hidden_layers=3, num_experts=1, num_experts_per_tok=1),
            attn_layer_period=3,
            attn_layer_offset=1,
            mamba_d_state=8,
            mamba_dt_rank=12,
        ),
        None,
    ),
    "jamba_experts": (
        JambaConfig(
            **SIZES | EXPERTS | dict(num_hidden_layers=4, num_experts=6),
            attn_layer_period=3,
            attn_layer_offset=1,
            expert_layer_period=2,
            expert_layer_offset=1,
            mamba_d_state=8,
            mamba_dt_rank=12,
        ),
        None,
    ),
    "joyai_llm_flash": (
        DeepseekV3Config(
            **without(SIZES, "head_dim") | EXPERTS | dict(num_key_value_heads=4),
            kv_lora_rank=24,
            q_lora_rank=16,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            v_head_dim=12,
            n_routed_experts=6,
            n_group=1,
            topk_group=1,
            n_shared_experts=1,
            moe_intermediate_size=32,
            first_k_dense_replace=1,
            routed_scaling_factor=2.5,
        ),
        lambda weights: fp8(weights, "_proj"),
    ),
    "flint": (
        FlintConfig(
            **SIZES | EXPERTS | SHARED,
            layer_types=["full_attention", "sliding_attention", "full_attention"],
            sliding_window=8,
            mlp_only_layers=[0],
            pad_token_id=None,
            bos_token_id=None,
            eos_token_id=None,
        ),
        flint,
    ),
    "kimi_linear": (
        KimiLinearConfig(
            **without(SIZES, "head_dim") | dict(num_key_value_heads=4, num_hidden_layers=3),
            layer_types=["linear_attention", "linear_attention", "full_attention"],
            mlp_layer_types=["dense", "sparse", "sparse"],
            linear_head_dim=12,
            linear_num_heads=3,
            kv_lora_rank=24,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            v_head_dim=12,
            num_local_experts=12,
            num_experts_per_tok=3,
            n_shared_experts=2,
            moe_intermediate_size=32,
            routed_scaling_factor=1.5,
            pad_token_id=None,
            bos_token_id=None,
            eos_token_id=None,
        ),
        kimi,
    ),
    "laguna": (
        LagunaConfig(
            **SIZES | EXPERTS | WINDOW | SHARED,
            num_attention_heads_per_layer=[4, 2, 6],
            moe_routed_scaling_factor=2.5,
            rope_parameters={
                "full_attention": {
                    "rope_type": "yarn",
                    "rope_theta": 10000.0,
                    "factor": 4.0,
                    "original_max_position_embeddings": 32,
                    "partial_rotary_factor": 0.5,
                },
                "sliding_attention": {
                    "rope_type": "default",
                    "rope_theta": 1000.0,
                    "partial_rotary_factor": 1.0,
                },
            },
        ),
        None,
    ),
    "laguna_values": (
        LagunaConfig(
            **SIZES | EXPERTS | SHARED,
            gating="per-element",
            rope_parameters={
                "full_attention": {"rope_type": "default", "rope_theta": 10000.0}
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
    "bailing_hybrid": (LING_3, lambda weights: (weights, ling_3(weights), None)),
    "bailing_hybrid-fp8": (LING_3, ling_3_fp8),
    "bitnet": (
        BitNetConfig(
            **without(SIZES, "head_dim"), tie_word_embeddings=True, bos_token_id=1, eos_token_id=2
        ),
        lambda weights: signs(weights, multiplies=True),
    ),
    "llama-signs": (LlamaConfig(**without(SIZES, "head_dim")), signs),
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
    "muse_glimmer": (
        MuseGlimmerTextConfig(
            **SIZES | WINDOW,
            final_logit_softcapping=20.0,
            layer_rope_theta=[0, 10000.0, 0],
            output_multiplier=0.4,
            post_norm_eps=1e-8,
            qk_scale_factor=3.87,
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
    "nemotron_h_puzzle": (
        PuzzleConfig(
            **without(SIZES | EXPERTS, "num_hidden_layers"),
            layers_block_type=[
                "linear_attention",
                "moe",
                "full_attention",
                "moe",
                "linear_attention",
            ],
            mamba_num_heads=4,
            mamba_head_dim=16,
            ssm_state_size=32,
            n_groups=2,
            n_routed_experts=6,
            block_configs=[
                {"block_type": "mamba"},
                {"block_type": "moe", "moe_intermediate_size": 32, "num_experts_per_tok": 2},
                {"block_type": "attention"},
                {"block_type": "moe", "moe_intermediate_size": 48, "num_experts_per_tok": 4},
                {"block_type": "mamba"},
            ],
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
    "param2moe": (
        Param2MoeConfig(
            **SIZES | EXPERTS,
            n_routed_experts=6,
            n_shared_experts=2,
            moe_intermediate_size=32,
            first_k_dense_replace=1,
            routed_scaling_factor=1.5,
        ),
        None,
    ),
    "parambharatgen": (LlamaConfig(**SIZES | dict(hidden_size=64)), None),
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
    "qwen4_moe": (
        Qwen4MoeTextConfig(
            **without(SIZES, "intermediate_size") | EXPERTS | SHARED | LINEAR,
            output_gate_type="sigmoid",
            hc_count=3,
            hc_lowrank=8,
            ple_layer_ids=[1, 3],  # the first layer is number 1
            heads_per_ngram=2,
            ngram_vocab_size_base=50,
            make_ngram_vocab_size_divisible_by=16,
            split_ngram_parts=4,
            indexer_n_heads=2,
            indexer_head_dim=16,
            indexer_budget=8,
            eos_token_id=7,
        ),
        qwen4,
    ),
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
    "seed_oss": (
        SeedOssConfig(**SIZES, attention_bias=True, attention_out_bias=False, pad_token_id=None),
        None,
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


if Bienenelfe1Config:
    TINY["bienenelfe1"] = (
        Bienenelfe1Config(
            **without(SIZES, "intermediate_size") | EXPERTS | dict(num_experts=12),
            moe_intermediate_size=32,
            shared_expert_intermediate_size=48,
            norm_topk_prob=False,
            sliding_window=9,
            layer_types=["sliding_attention", "full_attention", "sliding_attention"],
            rope_parameters={"rope_type": "default", "rope_theta": 2000.0},
            pad_token_id=None,
        ),
        lambda weights: fp8(weights, "_proj"),
    )
    old = TINY["bienenelfe1"][0].to_dict()
    old = {name: value for name, value in old.items() if name not in ("model_type", "architectures")}
    TINY["kolibri1"] = Kolibri1Config(**old), TINY["bienenelfe1"][1]
    # Layers that choose groups, with own keys and with those of an earlier layer, and others that
    # only look in the groups of the layer before. Everything is small enough to leave tokens out.
    TINY["kolibri1_1"] = (
        Kolibri1_1Config(
            **without(SIZES, "intermediate_size")
            | EXPERTS
            | dict(num_experts=12, num_hidden_layers=6),
            moe_intermediate_size=32,
            shared_expert_intermediate_size=48,
            mlp_only_layers=[0],
            mlp_only_intermediate_size=48,
            sliding_window=9,
            layer_types=["sliding_attention"]
            + ["indexed_attention"] * 2
            + ["sliding_attention"]
            + ["indexed_attention"] * 2,
            index_layers=[1, 4],
            kv_source_layers=[0, 1, 1, 3, 1, 5],
            index_topk=6,
            index_pool_size=16,
            index_compression=4,
            index_num_heads=2,
            index_num_local_tokens=4,
            index_num_sink_tokens=2,
            rope_parameters={"rope_type": "default", "rope_theta": 2000.0},
            pad_token_id=None,
        ),
        lambda weights: fp8(weights, "mlp.*_proj"),
    )
# This one runs its second block of layers three times.
TINY["inkling2_loop"] = (
    Inkling2LoopTextConfig(
        **without(SIZES, "intermediate_size") | dict(vocab_size=70, num_hidden_layers=6),
        unpadded_vocab_size=64,
        swa_num_attention_heads=SIZES["num_attention_heads"],
        swa_num_key_value_heads=SIZES["num_key_value_heads"],
        swa_head_dim=SIZES["head_dim"],
        sliding_window_size=8,
        d_rel=4,
        rel_extent=12,
        layer_types=["hybrid_sliding", "hybrid"] * 3,
        log_scaling_n_floor=16,
        moe_intermediate_size=32,
        n_routed_experts=6,
        num_experts_per_tok=2,
        qk_l2_clip_threshold=3.0,
        rel_l2_clip_threshold=1.0,
        n_layers_per_attn_res_block=2,
        loop_layer_index_start=2,
        loop_layer_index_end=4,
        loop_gate_rank=8,
    ),
    inkling,
)
TINY["hrm_text"] = (
    HrmTextConfig(
        **without(SIZES, "num_key_value_heads") | dict(num_hidden_layers=1, hidden_act="silu"),
        H_cycles=2,
        L_cycles=2,
        embedding_scale=3.0,
    ),
    None,
)
if DoryConfig:
    TINY["dory"] = (
        DoryConfig(
            **SIZES | dict(num_hidden_layers=5),
            n_input_layers=1,
            n_recurrent_layers=3,
            n_output_layers=1,
            sliding_window=9,
            layer_types=["full_attention" if n == 2 else "sliding_attention" for n in range(5)],
        ),
        dory_names,
    )
if ZayaConfig:
    TINY["zaya"] = (
        ZayaConfig(
            **without(SIZES, "intermediate_size") | dict(num_hidden_layers=3),
            num_experts=6,
            moe_intermediate_size=32,
            router_hidden_size=16,
            layer_types=["hybrid_sliding", "hybrid", "hybrid_sliding"],
            sliding_window=9,
            pad_token_id=None,
            bos_token_id=1,
            eos_token_id=2,
        ),
        None,
    )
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


def hunyuan_settings(config):
    """The settings as Tencent has them, where many are there once for each layer."""
    rope = dict(config.pop("rope_parameters"))
    each = lambda size: [size] * config["num_hidden_layers"]
    return config | dict(
        model_type="hunyuan",
        moe_topk=each(config["moe_topk"]),
        moe_intermediate_size=each(config["intermediate_size"]),
        num_shared_expert=each(1),
        rope_theta=rope.pop("rope_theta"),
        rope_scaling={"type": rope.pop("rope_type"), **rope},
        attention_head_dim=config["head_dim"],
        norm_topk_prob=True,
        norm_type="rms",
        use_mixed_mlp_moe=True,
        use_mla=False,
        use_qk_norm=True,
        v_head_dim=None,
        vit_path=None,
    )


def puzzle_settings(config):
    """As NVIDIA writes them: what each layer has for itself is only there."""
    own = {name for block in config["block_configs"] for name in block}
    config = {name: value for name, value in config.items() if name not in own}
    kinds = [block["block_type"] for block in config["block_configs"]]
    return config | {"blockwise_members": sorted(own), "layers_block_type": kinds}


def kimi_settings(config):
    """The settings as Moonshot AI has them. Its first layer has the number 1."""
    layers, experts = config["layer_types"], config["mlp_layer_types"]
    numbers = lambda kind: [n for n, other in enumerate(layers, 1) if other == kind]
    linear = dict(
        full_attn_layers=numbers("full_attention"),
        kda_layers=numbers("linear_attention"),
        head_dim=config["linear_head_dim"],
        num_heads=config["linear_num_heads"],
        short_conv_kernel_size=config["linear_conv_kernel_dim"],
    )
    extra = "layer_types", "mlp_layer_types", "pretraining_tp", "qk_head_dim"
    config = {n: v for n, v in config.items() if n not in extra and "linear_" not in n}
    return config | dict(
        linear_attn_config=linear,
        first_k_dense_replace=experts.count("dense"),
        mla_use_nope=True,
        moe_layer_freq=1,
        moe_router_activation_func="sigmoid",
        num_nextn_predict_layers=0,
        rope_scaling=None,
        rope_theta=10000.0,
        use_grouped_topk=True,
    )


def ling_3_settings(config):
    """The settings that only Ant Group's file has, and those with other names there."""
    names = {
        "model_max_length": "max_position_embeddings",
        "moe_renormalize": "norm_topk_prob",
        "num_expert_group": "n_group",
        "num_experts_per_token": "num_experts_per_tok",
        "attention_bias": "use_qkv_bias",
        "linear_head_dim": "head_dim",
    }
    extra = "linear_conv_kernel_dim", "linear_num_heads", "layer_types", "mlp_layer_types"
    left_out = "rope_parameters", "pretraining_tp", "head_dim", *extra
    limits = "expert_swiglu_limit_list", "share_expert_swiglu_limit_list"
    config = {names.get(n, n): v for n, v in config.items() if n not in left_out}
    return config | dict.fromkeys(limits) | dict(
        gated_attention_proj_granularity_type="head_wise",
        group_norm_size=1,
        linear_silu=True,
        moe_router_enable_expert_bias=True,
        moe_shared_expert_intermediate_size=config["moe_intermediate_size"],
        no_kda_lora=True,
        num_kv_heads_for_linear_attn=0,
        partial_rotary_factor=config["qk_rope_head_dim"] / config["head_dim"],
        rope_interleave=True,
        rope_scaling=None,
        rotary_dim=config["qk_rope_head_dim"],
        score_function="sigmoid",
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        use_bias=False,
        use_kda_lora=False,
        use_mla_nope=False,
        use_qk_norm=True,
    )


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


def scores(model, tokens, **more):
    # Gemma 3n: the tokens after these are for pictures and sound.
    text = model.config.get_text_config()
    known = text.vocab_size_per_layer_input if text.model_type == "gemma3n_text" else None
    with torch.inference_mode():
        found = model(tokens[None].to(model.device), **more).logits[0]
    return found[:, :known].float().cpu().contiguous()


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
            if config.model_type == "inkling2_loop_text":
                # Its layers run several times, which makes small differences large.
                small = "message_gate", "query", "conv", "static_weight", "weight_proj"
                for key, weight in model.named_parameters():
                    if any(part in key for part in small):
                        weight.mul_(0.2)
            if config.model_type == "dory":
                # These are small, and each model has them close to the same number.
                for key, weight in model.named_parameters():
                    if key.endswith(("sqk", "s_gate", "lambda_1", "lambda_2", "logit_scale")):
                        weight.mul_(config.initializer_range)
            for key, weight in model.named_buffers():
                if key.endswith(("layer_scalar", "score_correction_bias", "expert_bias", "balancing_biases")):
                    weight.uniform_(0.5, 1.5)
        model.save_pretrained(folder)
        (folder / "generation_config.json").unlink(missing_ok=True)
        if convert:
            file = folder / "model.safetensors"
            weights, new, settings = convert(load_file(file))
            with tempfile.TemporaryDirectory() as plain:
                model.config.save_pretrained(plain)
                save_file(weights, Path(plain) / "model.safetensors", {"format": "pt"})
                model = AutoModelForCausalLM.from_pretrained(plain, **options).eval()
            if settings and settings.get("quant_method") == "bitnet":
                round_inputs(model)
            save_file(new, file, {"format": "pt"})
            config = json.loads((folder / "config.json").read_text())
            # Newer versions of Transformers write this in another way than Google.
            for sizes in config.pop("per_layer_config", {}).values():
                config["global_head_dim"] = sizes["head_dim"]
                config["num_global_key_value_heads"] = sizes.get("num_key_value_heads")
            if config["model_type"] == "lfm3":
                config["rope_parameters"]["full_attention"]["rope_type"] = "default"
            has_pictures = any("vision" in name or "visual" in name for name in new)
            if has_pictures and convert is not inkling:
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
        if model.config.model_type == "inkling2_loop_text":
            file = folder / "config.json"
            config = inkling_settings(json.loads(file.read_text()))
            file.write_text(json.dumps(config, indent=2) + "\n")
        if model.config.model_type == "nemotron_h_puzzle":
            file = folder / "config.json"
            config = puzzle_settings(json.loads(file.read_text()))
            file.write_text(json.dumps(config, indent=2) + "\n")
        if model.config.model_type == "bailing_hybrid":
            file = folder / "config.json"
            config = ling_3_settings(json.loads(file.read_text()))
            file.write_text(json.dumps(config, indent=2) + "\n")
        if model.config.model_type == "kimi_linear":
            file = folder / "config.json"
            config = kimi_settings(json.loads(file.read_text()))
            file.write_text(json.dumps(config, indent=2) + "\n")
        if model.config.model_type == "hunyuan_v1_moe":
            file = folder / "config.json"
            config = hunyuan_settings(json.loads(file.read_text()))
            file.write_text(json.dumps(config, indent=2) + "\n")
        if (kind := SAME.get(name)) and kind == model.config.model_type:
            file = folder / "config.json"
            config = json.loads(file.read_text()) | {"model_type": name}
            file.write_text(json.dumps(config, indent=2) + "\n")
        if model.config.model_type in ("bailing_moe", "param2moe"):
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
        if model.config.model_type == "qwen4_moe_text":
            # It looks at groups of tokens, but not across the end of a text.
            tokens[[11, 20, 21]] = model.config.eos_token_id
        found = {"tokens": tokens.int(), "scores": scores(model, tokens)}
        if model.config.model_type == "hrm_text":
            # The prompt has the first 24 tokens, and each of them sees all others.
            prompt = (torch.arange(40) < 24).int()
            found["ahead"] = scores(model, tokens, token_type_ids=prompt[None])
        save_file(found, folder / "expected.data")


# How Kimi and Moonlight cut text into words. Their files say it only in Python code, which
# does not run here.
KIMI = (
    r"[\p{Han}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

# One number at a time
HUNYUAN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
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
    file = Path(folder, "hy.tiktoken")
    if file.exists():
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe

        ranks = load_tiktoken_bpe(str(file))
        encoding = tiktoken.Encoding("hunyuan", pat_str=HUNYUAN, mergeable_ranks=ranks, special_tokens={})
        return encoding.encode(text)
    file = Path(folder, "tokenizer.model")
    if file.exists() and not Path(folder, "tokenizer.json").exists():
        # Transformers cannot read all of these.
        from sentencepiece import SentencePieceProcessor

        return SentencePieceProcessor(model_file=str(file)).encode(text, add_bos=True)
    settings = json.loads(Path(folder, "config.json").read_text())
    if "auto_map" in settings or settings.get("model_type") not in CONFIG_MAPPING_NAMES:
        # Without the code of the publisher, which Transformers may not even have
        from tokenizers import Tokenizer

        return Tokenizer.from_file(str(Path(folder, "tokenizer.json"))).encode(text).ids
    tokenizer = AutoTokenizer.from_pretrained(folder, config=open_config(folder))
    return tokenizer(text).input_ids


def exact(folder, text, out, how="real"):
    """The scores in 64 bits, in place of `float32`. Where two experts have nearly the same
    score, this tells which one is right."""
    kind = open_config(folder).model_type
    code = importlib.import_module(f"transformers.models.{kind}.modeling_{kind}")
    code.torch = Wide()
    torch.Tensor.float = torch.Tensor.double
    ways = {"real": real, "layers": layers}
    ways[how](folder, text, out, kinds={"float32": "float64"})


class Wide:
    """`torch`, but `F32` is `F64`. The code in Transformers often asks for `F32`."""

    def __getattr__(self, name):
        return getattr(torch, "float64" if name in ("float32", "float") else name)


USUAL = {"float32": "float32", "bfloat16": "bfloat16"}


class Packed:
    """Two matrices of all experts of Inkling 2. They stay in their 4 or 8 bits, and each
    is only unpacked while it is used, because in `F32` they are too large for the memory."""

    def __init__(self, files, name, turns, dtype):
        ends = "", "_scale", "_amax", "_outer_scale_denominator"
        self.parts = {end: files[name + end].cuda() for end in ends if name + end in files}
        self.ends, self.turns, self.dtype = ends, turns, dtype

    def __getitem__(self, expert):
        i = int(expert)
        parts = {
            end: part if end == self.ends[-1] else part[i : i + 1]
            for end, part in self.parts.items()
        }
        target = torch.nn.Module()
        target.weight = torch.nn.Parameter(torch.empty(0, dtype=self.dtype))
        options = dict(source_patterns=self.ends, target_patterns=["weight"])
        unpack = loading.Inkling2LoopDequantizeExperts().convert
        weight = unpack(parts, model=target, full_layer_name="weight", **options)
        if self.turns:
            weight = loading.Interleave(dim=1).convert(weight, **options)
        return weight["weight"][0]


def open_packed(folder, config, dtype):
    """Inkling 2 with `Packed` experts"""
    files = {}
    for file in sorted(Path(folder).glob("model-*.safetensors")):
        files |= load_file(file)
    rest = {name: weight for name, weight in files.items() if ".experts." not in name}
    experts = inkling_model.Inkling2LoopExperts

    def init(self, config):
        torch.nn.Module.__init__(self)
        self.config, self.num_experts = config, config.n_routed_experts
        self.act_fn = inkling_model.Inkling2LoopSoftcappedSwiGLU(config)
        self._is_hf_initialized = True

    experts.__init__ = init
    with tempfile.TemporaryDirectory(dir=folder) as plain:
        rest = {name: weight for name, weight in rest.items() if ".visual." not in name}
        save_file(rest, Path(plain, "model.safetensors"), {"format": "pt"})
        name = "generation_config.json"
        Path(plain, name).write_bytes(Path(folder, name).read_bytes())
        model = AutoModelForCausalLM.from_pretrained(
            plain,
            config=config.text_config,
            dtype=dtype,
            attn_implementation="eager",
            experts_implementation="eager",
        ).cuda()
    for name, part in model.named_modules():
        if isinstance(part, experts):
            layer = re.search(r"layers\.(\d+)\.", name)[1]
            start = f"model.llm.layers.{layer}.mlp.experts."
            part.gate_up_proj = Packed(files, start + "w13_weight", True, dtype)
            part.down_proj = Packed(files, start + "w2_weight", False, dtype)
    return model


def real(folder, text, out, kinds=USUAL):
    tokens = read_tokens(folder, text)
    tokens = torch.tensor(tokens)
    found = {"tokens": tokens.int()}
    # Small codes become plain values, so that nothing else is rounded.
    settings = getattr(open_config(folder), "quantization_config", None)
    plain = {"fp8": FineGrainedFP8Config, "mxfp4": Mxfp4Config}
    kind = plain.get(settings["quant_method"]) if settings else None
    plain = kind(dequantize=True) if kind else None
    for name, kind in kinds.items():
        kind = getattr(torch, kind)
        config = open_config(folder)
        if config.model_type == "inkling2_loop":
            model = open_packed(folder, config, kind).eval()
            found[name] = scores(model, tokens).to(torch.float32)
            del model
            continue
        # Apertus 1.5 is only there together with its pictures.
        whole = type(config) not in AutoModelForCausalLM._model_mapping
        model = (AutoModelForMultimodalLM if whole else AutoModelForCausalLM).from_pretrained(
            folder,
            config=config,
            dtype=kind,
            attn_implementation="eager",
            experts_implementation="eager",
            quantization_config=plain,
            device_map="auto",  # what does not fit on the GPU stays on the CPU
        )
        if model.config.model_type == "bailing_moe" and not model.config.use_qk_norm:
            ling_1(model)
        if model.config.model_type == "bitnet":
            # Transformers opens a part of it in the type of the files.
            for part in model.parameters():
                part.data = part.data.to(kind)
        found[name] = scores(model.eval(), tokens).to(torch.float32)
        del model
    save_file(found, out)


# Types with the same layers as another one
SAME = {
    "exaone4_5": "exaone4",
    "gravity_moe": "deepseek_v3",
    "hunyuan": "hunyuan_v1_moe",
    "joyai_llm_flash": "deepseek_v3",
    "parambharatgen": "llama",
}
DECIMAL = "routed_scaling_factor", "kda_lower_bound"


def open_config(folder):
    settings = json.loads(Path(folder, "config.json").read_text())
    if settings["model_type"] == "hunyuan":
        settings["head_dim"] = settings["attention_head_dim"]
    if settings["model_type"] in SAME and "text_config" not in settings:
        config = AutoConfig.for_model(**settings | {"model_type": SAME[settings["model_type"]]})
    elif settings["model_type"] == "bailing_moe" and "score_function" not in settings:
        settings["head_dim"] = settings["hidden_size"] // settings["num_attention_heads"]
        settings |= LING_1
        config = AutoConfig.for_model(**settings)
    elif any(type(settings.get(name)) is int for name in DECIMAL):
        # Transformers does not accept these as whole numbers.
        settings |= {name: float(settings[name]) for name in DECIMAL if name in settings}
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


EXAONE = {
    "transformer.wte.": "model.embed_tokens.",
    "transformer.h.": "model.layers.",
    "transformer.ln_f.": "model.norm.",
    ".ln_1.": ".input_layernorm.",
    ".ln_2.": ".post_attention_layernorm.",
    ".attn.attention.out_proj.": ".self_attn.o_proj.",
    ".attn.attention.": ".self_attn.",
    ".c_fc_0.": ".gate_proj.",
    ".c_fc_1.": ".up_proj.",
    ".c_proj.": ".down_proj.",
}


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
    # EXAONE Deep
    if name.startswith("transformer."):
        for old, new in EXAONE.items():
            name = name.replace(old, new)
    # Aleph Alpha
    name = name.replace(".post_attn_norm.", ".post_self_attn_layernorm.")
    name = name.replace(".post_ffn_norm.", ".post_mlp_layernorm.")
    name = name.replace(".moe.router.expert_bias", ".mlp.gate.e_score_correction_bias")
    # Laguna
    old = ".mlp.experts.e_score_correction_bias"
    name = name.replace(old, ".mlp.gate.e_score_correction_bias")
    name = name.replace(".mlp.moe_statics.", ".mlp.gate.moe_statics.")  # ERNIE
    # Mixtral
    name = re.sub(r"\.block_sparse_moe\.(gate\.|experts\.\d|shared_experts)", r".mlp.\1", name)
    # Kimi Linear
    name = re.sub(r"\.self_attn\.(A_log|dt_bias|f_[ab]_proj)", r".self_attn.forget_gate.\1", name)
    name = name.replace(".softmax_offset", ".sinks")  # Flint
    return name.replace(".router.layer.", ".router.")


class Stack:
    """The weights of all experts of a layer. Each is only there while it is used,
    because all of them in `F32` can be too large for the memory."""

    def __init__(self, read):
        self.read = read

    def __getitem__(self, expert):
        return self.read(int(expert)).float()


class Table(torch.nn.Module):
    """An embedding that stays in its files. Only the rows that a text needs are read."""

    def __init__(self, parts, scale, dtype, device):
        super().__init__()
        self.parts, self.scale, self.dtype, self.device = parts, scale, dtype, device
        self.rows = parts[0].get_shape()[0]
        assert all(part.get_shape()[0] == self.rows for part in parts[:-1])

    @property
    def weight(self):
        """Transformers only asks on which device it is."""
        return torch.empty(0, device=self.device)

    def forward(self, ids):
        wanted, places = ids.cpu().unique(return_inverse=True)
        wanted = [divmod(row, self.rows) for row in wanted.tolist()]
        rows = torch.cat([self.parts[part][row : row + 1] for part, row in wanted])
        return (rows.to(self.device).float() * self.scale).to(self.dtype)[places.to(self.device)]


def layers(folder, text, out, device="cuda", kinds=USUAL):
    """The same as `real` for models that are too large for the memory. Each layer is
    only there while it runs. For plain weights and FP8."""
    tokens = read_tokens(folder, text)
    tokens = torch.tensor(tokens)
    found = {"tokens": tokens.int()}
    config = open_config(folder)
    settings = getattr(config, "quantization_config", None) or {}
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
        ends = "_scale", "_scale_inv", ".weight_scale"
        scales = [name + end for end in ends if name + end in where]
        if not scales:
            return weight
        scales = read(scales[0]).float()
        if scales.numel() == 1 or (scales.shape[-1] == 1 and len(scales) == len(weight)):
            return weight.float() * scales  # one for each row or each matrix
        rows, columns = settings.get("weight_block_size") or (128, 128)
        sizes = -(-weight.shape[0] // rows), -(-weight.shape[1] // columns)
        assert sizes == tuple(scales.shape), name
        wide = scales.repeat_interleave(rows, 0).repeat_interleave(columns, 1)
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
            if first in where and dtype != torch.bfloat16:
                for weight in "gate_up_proj", "down_proj":
                    del part._parameters[weight]
                    stack = Stack(partial(expert, f"{prefix}{name}.{weight}"))
                    setattr(part, weight, stack)
        for name, part in [*module.named_modules()]:
            if f"{prefix}{name}.shard_0.weight" in where:  # Qwen4
                count = sum(key.startswith(f"{prefix}{name}.shard_") for key in where)
                parts = [where[f"{prefix}{name}.shard_{i}.weight"] for i in range(count)]
                parts = [file.get_slice(stored) for file, stored in parts]
                scale = f"{prefix}{name}.weight_scale"
                scale = read(scale).float() if scale in where else 1.0
                module.set_submodule(name, Table(parts, scale, dtype, device))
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
            if name not in where:  # Laguna
                name = name.replace(".shared_experts.", ".shared_expert.")
            joined = re.sub(r"\.[qkv]_proj\.", ".query_key_value.", name)
            apart = [name.replace(".conv1d.", f".{part}_conv1d.") for part in "qkv"]
            if name in where:
                pairs = [(target.data, read(name))]
            elif joined in where:  # Ling has the three in one weight, one below the other
                rows = len(target)
                weight = read(joined)
                first = {"q": 0, "k": len(weight) - 2 * rows, "v": len(weight) - rows}
                first = first[name.split("_proj")[0][-1]]
                pairs = [(target.data, weight[first : first + rows])]
            elif apart[0] in where:  # Kimi Linear
                pairs = [(target.data, torch.cat([read(part) for part in apart]))]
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

    for kind, dtype in kinds.items():
        dtype = getattr(torch, dtype)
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
        for name, part in [*model.model.named_parameters(recurse=False)]:  # ZAYA1
            weight = read(f"model.{name}").to(dtype)
            assert weight.shape == part.shape, name
            setattr(model.model, name, torch.nn.Parameter(weight))
        head = "lm_head." if "lm_head.weight" in where else "model.embed_tokens."
        fill(model.lm_head, head, dtype)
        long_head(model)  # again, because the weights are only there now
        for i, layer in enumerate(model.model.layers):
            prefix = f"model.layers.{i}."
            before = lambda layer, _, prefix=prefix: fill(layer, prefix, dtype)
            layer.register_forward_pre_hook(before)
            layer.register_forward_hook(empty)
        with torch.inference_mode():
            found[kind] = model(tokens[None].to(device), use_cache=False).logits[0].to(torch.float32).cpu()
        del model
    save_file(found, out)


if __name__ == "__main__":
    ways = {"tiny": tiny, "real": real, "layers": layers, "exact": exact}
    ways[sys.argv[1]](*sys.argv[2:])
