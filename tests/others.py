"""Writes the scores of models that Transformers does not have, for the tests to compare with.

    python tests/others.py tiny [MODEL..]          # tests/data
    python tests/others.py real FOLDER TEXT OUT    # a published model

The publishers of these models have their own code. Each function here does the same as that
code, but only for whole texts, and one layer at a time. Needs the same as `reference.py`.
`mistral_large5.py` is for one more model, whose files have other names.
"""

import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import LlamaConfig
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

from reference import read_tokens


class Weights:
    """The weights of a published model. All of them have to be used, with the right sizes."""

    def __init__(self, folder, dtype, device):
        files = [safe_open(file, "pt") for file in sorted(Path(folder).glob("*.safetensors"))]
        self.where = {name: file for file in files for name in file.keys()}
        self.left = set(self.where)
        self.dtype, self.device = dtype, device

    def __contains__(self, name):
        return name in self.where

    def __call__(self, name, *shape, exact=False):
        """With `exact`, the values stay as they are stored."""
        weight = self.where[name].get_tensor(name)
        assert tuple(weight.shape) == shape, (name, weight.shape, shape)
        self.left.discard(name)
        weight = weight.to(self.device)  # Many kinds of numbers take long on the CPU.
        weight = weight if exact else weight.to(self.dtype)
        # FP8: one number for each block
        scale = f"{name}_scale"
        scale = f"{scale}_inv" if f"{scale}_inv" in self.where else scale
        scale = f"{name}.weight_scale" if f"{name}.weight_scale" in self.where else scale
        if scale in self.where:
            self.left.discard(scale)
            scale = self.where[scale].get_tensor(scale).to(self.device)
            if scale.dtype == torch.uint8:
                scale = torch.exp2(scale.float() - 127)  # Only an exponent
            scale = scale.to(self.dtype)
            for axis, (size, blocks) in enumerate(zip(shape, scale.shape)):
                # Blocks have a power of two as their size, and the last one can be smaller.
                block = size // blocks if size % blocks == 0 else 2 ** math.ceil(math.log2(size / blocks))
                scale = scale.repeat_interleave(block, axis).narrow(axis, 0, size)
            weight = weight * scale
        return weight


# Many of the first ones are multiplied and added. The others are added to 1, and multiply what
# goes through every layer. With the last one, a tiny model with many layers makes small
# differences large.
SMALL = ("lambda_", "_output_norm.", "router_norm", "source_norm", ".input_norm.", "attention.in_proj.")
SMALL += ("_res_proj.", "mlp.experts.down_proj")  # AliceAI


class Random:
    """Makes each weight when it is asked for."""

    def __init__(self):
        self.made = {}

    def __call__(self, name, *shape, exact=False):
        if name not in self.made:
            # Larger than usual, so that every part changes the scores
            is_matrix = len(shape) >= 2
            weight = torch.randn(shape) * 0.3 if is_matrix else torch.rand(shape) + 0.5
            if any(part in name for part in SMALL):
                weight = weight * 0.2
            self.made[name] = weight
        return self.made[name]


def linear(w, name, x, size, bias=False):
    y = x @ w(f"{name}.weight", size, x.shape[-1]).T
    return y + w(f"{name}.bias", size) if bias else y


def rms_norm(x, eps, groups=1):
    kind, x = x.dtype, x.float()
    parts = x.reshape(*x.shape[:-1], groups, -1)
    long = parts.pow(2).mean(-1, keepdim=True) + eps
    return (parts * torch.rsqrt(long)).reshape(x.shape).to(kind)


def norm(w, name, x, eps, groups=1):
    return rms_norm(x, eps, groups) * w(f"{name}.weight", x.shape[-1])


def split(x, heads):
    """`[positions, heads * size]` as `[heads, positions, size]`"""
    return x.reshape(len(x), heads, -1).transpose(0, 1)


def join(x):
    return x.transpose(0, 1).reshape(x.shape[1], -1)


def angles(s, count, rope=None, device="cpu"):
    """How far each pair of values turns at each position, and a factor for all of them"""
    rope = {"rope_theta": s.get("rope_theta", 10000.0)} | (rope or {})
    size = s["head_dim"]
    kind = rope.get("rope_type", "default")
    if kind == "default":
        size = int(size * rope.get("partial_rotary_factor", 1.0))
        speeds = 1.0 / rope["rope_theta"] ** (torch.arange(0, size, 2).float() / size)
        factor = 1.0
    else:
        names = "hidden_size", "num_attention_heads", "head_dim", "max_position_embeddings"
        config = LlamaConfig(**{name: s[name] for name in names}, rope_parameters=rope)
        speeds, factor = ROPE_INIT_FUNCTIONS[kind](config, "cpu", seq_len=count)
    turns = torch.outer(torch.arange(count).float(), speeds.float())
    return turns.to(device), factor


def turn(x, rope):
    """Rotary position embeddings for the first values of `[heads, positions, size]`"""
    turns, factor = rope
    kind, x = x.dtype, x.float()
    half = turns.shape[-1]
    a, b, rest = x[..., :half], x[..., half : 2 * half], x[..., 2 * half :]
    cos, sin = turns.cos() * factor, turns.sin() * factor
    return torch.cat((a * cos - b * sin, b * cos + a * sin, rest), -1).to(kind)


def attention(q, k, v, window=None):
    """Each position sees itself and the ones before it, up to `window` in all."""
    repeat = len(q) // len(k)
    k, v = k.repeat_interleave(repeat, 0), v.repeat_interleave(repeat, 0)
    places = torch.arange(q.shape[1], device=q.device)
    distance = places[:, None] - places
    seen = distance >= 0
    if window:
        seen &= distance < window
    return F.scaled_dot_product_attention(q, k, v, attn_mask=seen)


def gated(w, name, x, inner, activation=F.silu):
    y = activation(linear(w, f"{name}.gate_proj", x, inner))
    return linear(w, f"{name}.down_proj", y * linear(w, f"{name}.up_proj", x, inner), x.shape[-1])


def usual(s, w, x, name, ropes, index, bias=False, output_bias=False, norms=False, gate=False):
    """Attention as in Llama, with a few additions"""
    heads, few, size = s["num_attention_heads"], s["num_key_value_heads"], s["head_dim"]
    q = split(linear(w, f"{name}.q_proj", x, heads * size, bias), heads)
    k = split(linear(w, f"{name}.k_proj", x, few * size, bias), few)
    v = split(linear(w, f"{name}.v_proj", x, few * size, bias), few)
    if norms:
        q = norm(w, f"{name}.q_norm", q, s["rms_norm_eps"])
        k = norm(w, f"{name}.k_norm", k, s["rms_norm_eps"])
    kind = s["layer_types"][index] if "layer_types" in s else "full_attention"
    if rope := ropes.get(kind):
        q, k = turn(q, rope), turn(k, rope)
    window = s["sliding_window"] if kind == "sliding_attention" else None
    y = join(attention(q, k, v, window))
    if gate:
        y = y * linear(w, f"{name}.o_gate", x, heads * size).sigmoid()
    return linear(w, f"{name}.o_proj", y, x.shape[-1], output_bias)


def both(s, count, device):
    """The angles for each kind of layer"""
    rope = s.get("rope_parameters") or s.get("rope_scaling") or {}
    if "full_attention" in rope:
        return {kind: angles(s, count, one, device) for kind, one in rope.items()}
    return {"full_attention": angles(s, count, rope, device)}


def decoder(s, w, tokens, layer, embed=1.0, factor=1.0, groups=1, names=None):
    names = names or ("model.embed_tokens", "model.layers", "model.norm")
    shape = s["vocab_size"], s["hidden_size"]
    x = w(f"{names[0]}.weight", *shape)[tokens] * embed
    for index in range(s["num_hidden_layers"]):
        x = layer(index, f"{names[1]}.{index}", x)
    x = norm(w, names[2], x, s["rms_norm_eps"], groups)
    is_tied = s.get("tie_word_embeddings", True)
    head = f"{names[0]}.weight" if is_tied else "lm_head.weight"
    return x * factor @ w(head, *shape).T


def before(s, w, mixer, feed_forward, factor=1.0, groups=1):
    """A layer that adds what its two parts give, with a norm before each"""
    names = "input_layernorm", "post_attention_layernorm"

    def layer(index, name, x):
        for part, part_norm in zip((mixer, feed_forward), names):
            y = norm(w, f"{name}.{part_norm}", x, s["rms_norm_eps"], groups)
            x = x + part(index, name, y) * factor
        return x

    return layer


def like_llama(s, w, tokens, groups=1, **options):
    ropes = both(s, len(tokens), tokens.device)
    mixer = lambda index, name, x: usual(s, w, x, f"{name}.self_attn", ropes, index, **options)
    mlp = lambda _, name, x: gated(w, f"{name}.mlp", x, s["intermediate_size"])
    layer = before(s, w, mixer, mlp, groups=groups)
    return decoder(s, w, tokens, layer, groups=groups)


def mimo(s, w, tokens):
    return like_llama(s, w, tokens, bias=True)


def pangu(s, w, tokens):
    return like_llama(s, w, tokens, bias=True, output_bias=True)


def with_norms(s, w, tokens):
    return like_llama(s, w, tokens, norms=True)


def alice_ai(s, w, tokens):
    """Each part of a layer reads a mix of the embedding and of what each block of layers found."""
    hidden, eps, size = s["hidden_size"], s["rms_norm_eps"], s["head_dim"]
    heads, few = s["num_attention_heads"], s["num_key_value_heads"]
    rope = {"partial_rotary_factor": s["partial_rotary_factor"]}
    rope = angles(s, len(tokens), rope, tokens.device)

    def shifted(name, x):
        return (rms_norm(x, eps).float() * (1 + w(f"{name}.weight", x.shape[-1]).float())).to(x.dtype)

    def mix(name, blocks):
        blocks = torch.stack(blocks)
        keys = rms_norm(blocks.float(), eps) * w(f"{name}_norm_weight", hidden).float()
        scores = keys.to(blocks.dtype).float() @ w(f"{name}_proj.weight", 1, hidden).float().T
        return (blocks * scores.softmax(0).to(blocks.dtype)).sum(0)

    def full(name, x):
        q, gate = linear(w, f"{name}.q_proj", x, 2 * heads * size).unflatten(-1, (heads, -1)).chunk(2, -1)
        k, v = (split(linear(w, f"{name}.{part}_proj", x, few * size), few) for part in "kv")
        q = turn(shifted(f"{name}.q_norm", q.transpose(0, 1)), rope)
        k = turn(shifted(f"{name}.k_norm", k), rope)
        y = join(attention(q, k, v)) * gate.flatten(-2).sigmoid()
        return linear(w, f"{name}.o_proj", y, hidden)

    def delta(name, x):
        heads, size = s["linear_num_key_heads"], s["linear_key_head_dim"]
        q, k, v = (
            split(convolve(w, f"{name}.{part}_conv1d", linear(w, f"{name}.{part}_proj", x, heads * size)), heads)
            for part in "qkv"
        )
        fade, gate = (
            split(linear(w, f"{name}.{part}_b_proj", linear(w, f"{name}.{part}_a_proj", x, size), heads * size), heads)
            for part in "fg"
        )
        speed = w(f"{name}.a_log_bias", heads).float().exp()[:, None, None]
        bias = w(f"{name}.dt_bias", heads * size).float().reshape(heads, 1, size)
        keep = (-speed * F.softplus(fade.float() + bias)).exp()
        rates = linear(w, f"{name}.b_proj", x, heads).float().sigmoid().T
        # With the same small number as in the kernel that the model's own code uses on a GPU
        q, k = (x.float() / (x.float().square().sum(-1, keepdim=True) + 1e-6).sqrt() for x in (q, k))
        q, v = q * size**-0.5, v.float()
        table, out = torch.zeros(heads, size, size, device=x.device), []
        for i in range(len(x)):
            table = table * keep[:, i, :, None]
            key = k[:, i, :, None]
            wrong = v[:, i, None] - key.mT @ table
            table = table + rates[:, i, None, None] * key @ wrong
            out.append((q[:, i, None] @ table)[:, 0])
        y = norm(w, f"{name}.o_norm", torch.stack(out, 1).to(x.dtype), eps) * gate.sigmoid()
        return linear(w, f"{name}.o_proj", join(y), hidden)

    def experts(name, x):
        count, inner = s["num_experts"], s["moe_intermediate_size"]
        scores = (x.float() @ w(f"{name}.gate.weight", count, hidden).float().T).sigmoid()
        bias = w(f"{name}.gate.e_score_correction_bias", count).float()
        chosen = (scores + bias).topk(s["num_experts_per_tok"], -1).indices
        shares = scores.gather(-1, chosen)
        shares = (shares / shares.sum(-1, keepdim=True)).to(x.dtype)
        wide = w(f"{name}.experts.gate_up_proj", count, 2 * inner, hidden)
        down = w(f"{name}.experts.down_proj", count, hidden, inner)
        y = torch.zeros_like(x)
        for expert in range(count):
            rows, places = torch.where(chosen == expert)
            gate, up = (x[rows] @ wide[expert].T).chunk(2, -1)
            y.index_add_(0, rows, (F.silu(gate) * up) @ down[expert].T * shares[rows, places, None])
        shared = gated(w, f"{name}.shared_expert", x, s["shared_expert_intermediate_size"])
        return y + shared * linear(w, f"{name}.shared_expert_gate", x, 1).sigmoid()

    blocks = [w("model.embed_tokens.weight", s["vocab_size"], hidden)[tokens]]
    for index in range(s["num_hidden_layers"]):
        name = f"model.layers.{index}"
        x = mix(f"{name}.attn_res", blocks) if index else blocks[0]
        x = shifted(f"{name}.input_layernorm", x)
        is_linear = s["layer_types"][index] == "linear_attention"
        y = delta(f"{name}.linear_attn", x) if is_linear else full(f"{name}.self_attn", x)
        if index % s["block_attn_res_block_size"]:
            blocks[-1] = blocks[-1] + y
        else:
            blocks.append(y)
        x = shifted(f"{name}.post_attention_layernorm", mix(f"{name}.mlp_res", blocks))
        blocks[-1] = blocks[-1] + experts(f"{name}.mlp", x)
    x = shifted("model.norm", mix("model.attnres_final.res", blocks))
    return x @ w("lm_head.weight", s["vocab_size"], hidden).T


def trillion(s, w, tokens):
    """Every few layers, positions do not turn, but make queries longer."""
    heads, few, size = s["num_attention_heads"], s["num_key_value_heads"], s["head_dim"]
    rope = angles(s, len(tokens), device=tokens.device)
    places = torch.arange(len(tokens), device=tokens.device).float()
    sharper = ((places + 1) / s["floor_scale"]).floor().add(1).log() * s["attn_scale"] + 1

    def mixer(index, name, x):
        q, k, v = (
            split(linear(w, f"{name}.self_attn.{part}_proj", x, count * size), count)
            for part, count in (("q", heads), ("k", few), ("v", few))
        )
        if (index + 1) % s["global_attention_freq"]:
            q, k = turn(q, rope), turn(k, rope)
        elif s["attn_temperature_tuning"]:
            q = (q * sharper[:, None]).to(q.dtype)
        return linear(w, f"{name}.self_attn.o_proj", join(attention(q, k, v)), x.shape[-1])

    mlp = lambda _, name, x: gated(w, f"{name}.mlp", x, s["intermediate_size"])
    return decoder(s, w, tokens, before(s, w, mixer, mlp))


def k2_horizon(s, w, tokens):
    """Some have experts, also for the values of attention, and gates."""
    groups, hidden = s["layernorm_num_groups"], s["hidden_size"]
    if not s.get("num_experts"):
        return like_llama(s, w, tokens, groups=groups)
    heads, few, size = s["num_attention_heads"], s["num_key_value_heads"], s["head_dim"]
    rope = both(s, len(tokens), tokens.device)["full_attention"]

    def choose(name, x, many, count):
        scores = (x @ w(f"{name}.weight", many, hidden).T).float().sigmoid()
        best = (scores + w(f"{name}.bias", many).float()).topk(count).indices
        shares = scores.gather(1, best)
        return best, shares / shares.sum(-1, keepdim=True) * s["router_scaling_factor"]

    def mix(x, size, best, shares, one):
        y = torch.zeros(len(x), size, device=x.device)
        for i in range(int(one.many)):
            row, place = (best == i).nonzero(as_tuple=True)
            y.index_add_(0, row, one(i, x[row]).float() * shares[row, place, None])
        return y.to(x.dtype)

    def mixer(index, name, x):
        name = f"{name}.self_attn"
        q = split(linear(w, f"{name}.q_proj", x, heads * size), heads)
        k = split(linear(w, f"{name}.k_proj", x, few * size), few)
        if index in s["mlp_only_layers"]:
            v = linear(w, f"{name}.v_proj", x, few * size)
        else:
            one = lambda i, x: F.silu(linear(w, f"{name}.v_experts.{i}", x, few * size))
            one.many = s["mova_num_experts"]
            chosen = choose(f"{name}.v_router", x, one.many, s["mova_num_experts_per_tok"])
            v = mix(x, few * size, *chosen, one)
        y = join(attention(turn(q, rope), turn(k, rope), split(v, few)))
        if s.get("attention_gate_func"):
            y = y * F.softplus(linear(w, f"{name}.gate_proj", x, heads * size), beta=math.log(2))
        return linear(w, f"{name}.o_proj", y, hidden)

    def mlp(index, name, x):
        name, inner = f"{name}.mlp", s["moe_intermediate_size"]
        if index in s["mlp_only_layers"]:
            return gated(w, name, x, s["intermediate_size"])
        one = lambda i, x: gated(w, f"{name}.experts.{i}", x, inner)
        one.many = s["num_experts"]
        y = mix(x, hidden, *choose(f"{name}.gate", x, one.many, s["num_experts_per_tok"]), one)
        return y + gated(w, f"{name}.shared_experts", x, inner * s["num_shared_experts"])

    return decoder(s, w, tokens, before(s, w, mixer, mlp, groups=groups), groups=groups)


def nanbeige(s, w, tokens):
    """All layers run several times, with the last norm between."""
    ropes = both(s, len(tokens), tokens.device)
    mixer = lambda index, name, x: usual(s, w, x, f"{name}.self_attn", ropes, index)
    mlp = lambda _, name, x: gated(w, f"{name}.mlp", x, s["intermediate_size"])
    one, count = before(s, w, mixer, mlp), s["num_hidden_layers"]

    def layer(index, _, x):
        if index and index % count == 0:
            x = norm(w, "model.norm", x, s["rms_norm_eps"])
        return one(index % count, f"model.layers.{index % count}", x)

    all_times = s | {"num_hidden_layers": count * s["num_loops"]}
    return decoder(all_times, w, tokens, layer)


def spark(s, w, tokens):
    ropes = both(s, len(tokens), tokens.device)
    heads, few, size = s["num_attention_heads"], s["num_key_value_heads"], s["head_dim"]

    def mixer(index, name, x):
        name, kind = f"{name}.self_attn", s["layer_types"][index]
        sizes = [heads * size, few * size, few * size]
        q, k, v = linear(w, f"{name}.q_k_v_proj", x, sum(sizes)).split(sizes, -1)
        q, k = turn(split(q, heads), ropes[kind]), turn(split(k, few), ropes[kind])
        window = s["sliding_window"] if kind == "sliding_attention" else None
        y = attention(q, k, split(v, few), window)
        gates = linear(w, f"{name}.g_proj", x, heads).float().sigmoid().to(x.dtype)
        return linear(w, f"{name}.out_proj", join(y * gates.T[..., None]), x.shape[-1])

    mlp = lambda _, name, x: gated(w, f"{name}.mlp", x, s["intermediate_size"], F.gelu)
    names = "model.embedding", "model.layers", "model.norm"
    return decoder(s, w, tokens, before(s, w, mixer, mlp), names=names)


def slopes(heads):
    """How fast each head forgets"""
    power = 2 ** math.floor(math.log2(heads))
    first = [2 ** (-8 * i / power) for i in range(1, power + 1)]
    other = [2 ** (-8 * i / (2 * power)) for i in range(1, 2 * power + 1, 2)]
    return torch.tensor(first + other[: heads - power])


def lightning(q, k, v, fading):
    """Linear attention where each head forgets at a speed of its own"""
    kind = q.dtype
    q, k, v = q.float(), k.float(), v.float()
    keep = (-fading).exp().to(q.device)[:, None, None]
    state = torch.zeros(len(q), k.shape[-1], v.shape[-1], device=q.device)
    out = []
    for i in range(q.shape[1]):
        state = state * keep + k[:, i, :, None] * v[:, i, None, :]
        out.append((q[:, i, None, :] @ state)[:, 0])
    return (torch.stack(out, 1) / math.sqrt(q.shape[-1])).to(kind)


def minicpm(s, w, tokens):
    ropes = both(s, len(tokens), tokens.device)
    heads, size, eps = s["num_attention_heads"], s["head_dim"], s["rms_norm_eps"]

    def linear_attention(name, x):
        q, k, v = (split(linear(w, f"{name}.{part}_proj", x, heads * size), heads) for part in "qkv")
        q, k = norm(w, f"{name}.q_norm", q, eps), norm(w, f"{name}.k_norm", k, eps)
        q, k = turn(q, ropes["full_attention"]), turn(k, ropes["full_attention"])
        y = join(lightning(q, k, v, slopes(heads)))
        y = norm(w, f"{name}.o_norm", y, eps)
        y = y * linear(w, f"{name}.z_proj", x, heads * size).sigmoid()
        return linear(w, f"{name}.o_proj", y, x.shape[-1])

    def mixer(index, name, x):
        name = f"{name}.self_attn"
        if "mixer_types" not in s:
            return usual(s, w, x, name, ropes, index)
        if s["mixer_types"][index] == "lightning-attn":
            return linear_attention(name, x)
        # OpenBMB leaves out positions here in texts with more than 8192 tokens.
        assert len(x) <= s["sparse_config"]["dense_len"]
        return usual(s, w, x, name, {}, index, gate=True)

    mlp = lambda _, name, x: gated(w, f"{name}.mlp", x, s["intermediate_size"])
    factor = s["scale_depth"] / math.sqrt(s["num_hidden_layers"])
    layer = before(s, w, mixer, mlp, factor)
    scores = s["dim_model_base"] / s["hidden_size"]
    return decoder(s, w, tokens, layer, s["scale_emb"], scores)


def ring(s, w, tokens):
    heads, few, size = s["num_attention_heads"], s["num_key_value_heads"], s["head_dim"]
    eps, count, group = s["rms_norm_eps"], s["num_hidden_layers"], s["layer_group_size"]
    part = {"partial_rotary_factor": s["partial_rotary_factor"]}
    rope = angles(s, len(tokens), part, tokens.device)

    def mixer(index, name, x):
        name = f"{name}.attention"
        is_usual = (index + 1) % group == 0 or index >= count // group * group
        keys = few if is_usual else heads
        sizes = [heads * size, keys * size, keys * size]
        q, k, v = linear(w, f"{name}.query_key_value", x, sum(sizes)).split(sizes, -1)
        q = norm(w, f"{name}.query_layernorm", split(q, heads), eps)
        k = norm(w, f"{name}.key_layernorm", split(k, keys), eps)
        q, k, v = turn(q, rope), turn(k, rope), split(v, keys)
        if is_usual:
            y = join(attention(q, k, v))
        else:
            fading = slopes(heads) * (1 - (index - 1) / (count - 1) + 1e-5)
            y = join(lightning(q, k, v, fading))
            y = norm(w, f"{name}.g_norm", y, eps, s["group_norm_size"])
            y = y * linear(w, f"{name}.g_proj", x, heads * size).sigmoid()
        return linear(w, f"{name}.dense", y, x.shape[-1])

    def mlp(index, name, x):
        name = f"{name}.mlp"
        if index < s["first_k_dense_replace"]:
            return gated(w, name, x, s["intermediate_size"])
        experts, chosen = s["num_experts"], s["num_experts_per_tok"]
        shares = x.float() @ w(f"{name}.gate.weight", experts, x.shape[-1]).float().T
        shares = shares.sigmoid()
        points = shares + w(f"{name}.gate.expert_bias", experts).float()
        groups = points.view(len(x), s["n_group"], -1)
        best = groups.topk(2, -1).values.sum(-1).topk(s["topk_group"], -1).indices
        allowed = torch.zeros(len(x), s["n_group"], dtype=torch.bool, device=x.device)
        allowed.scatter_(1, best, True)
        allowed = allowed.repeat_interleave(experts // s["n_group"], 1)
        found = points.masked_fill(~allowed, -torch.inf).topk(chosen, -1).indices
        shares = shares.gather(1, found)
        shares = shares / shares.sum(-1, keepdim=True) * s["routed_scaling_factor"]
        inner, y = s["moe_intermediate_size"], torch.zeros_like(x)
        for expert in range(experts):
            rows, place = (found == expert).nonzero(as_tuple=True)
            # Also those that nobody chose, because every weight has to be used
            one = gated(w, f"{name}.experts.{expert}", x[rows], inner)
            y[rows] += (one * shares[rows, place, None]).to(y.dtype)
        shared = inner * s["num_shared_experts"]
        return y + gated(w, f"{name}.shared_experts", x, shared)

    names = "model.word_embeddings", "model.layers", "model.norm"
    return decoder(s, w, tokens, before(s, w, mixer, mlp), names=names)


def sarvam_moe(s, w, tokens):
    """The same as Ring, without its linear attention"""
    return ring(s | dict(layer_group_size=1, partial_rotary_factor=1.0), w, tokens)


def motif(s, w, tokens):
    """In each group of queries, the last one finds noise, which the others give up."""
    size, eps = s["head_dim"], s["rms_norm_eps"]
    groups = s.get("num_noise_heads") or s["num_attention_heads"] // 2
    each = s["num_attention_heads"] // groups
    rope = angles(s, len(tokens), device=tokens.device)

    def mixer(index, name, x):
        name = f"{name}.self_attn"
        q = turn(split(linear(w, f"{name}.q_proj", x, groups * each * size), groups * each), rope)
        k = turn(split(linear(w, f"{name}.k_proj", x, 2 * groups * size), 2 * groups), rope)
        v = split(linear(w, f"{name}.v_proj", x, 2 * groups * size), groups)
        q, k = q.unflatten(0, (groups, each)), k.unflatten(0, (groups, 2))
        found = attention(q[:, :-1].flatten(0, 1), k[:, 0], v)
        noise = attention(q[:, -1], k[:, 1], v).repeat_interleave(each - 1, 0)
        q1, k1, q2, k2 = (w(f"{name}.lambda_{part}", size).float() for part in ("q1", "k1", "q2", "k2"))
        start = 0.8 - 0.6 * math.exp(-0.3 * (index - 1))
        much = (q1 * k1).sum().exp() - (q2 * k2).sum().exp() + start
        y = found - much.to(x.dtype) * noise
        y = norm(w, f"{name}.subln", y, s.get("attn_rms_norm_eps", 1e-5)) * (1 - start)
        return linear(w, f"{name}.o_proj", join(y), x.shape[-1])

    def mlp(_, name, x):
        name = f"{name}.mlp"

        def poly_norm(x):
            kind, x = x.dtype, x.float()
            one = lambda x: x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()
            three = w(f"{name}.act_fn.weight", 3).float()
            y = three[0] * one(x**3) + three[1] * one(x**2) + three[2] * one(x)
            return (y + w(f"{name}.act_fn.bias", 1).float()).to(kind)

        return gated(w, name, x, s["intermediate_size"], poly_norm)

    return decoder(s, w, tokens, before(s, w, mixer, mlp))


def convolve(w, name, x):
    """Each value with the three before it"""
    size = x.shape[-1]
    wide = F.pad(x.T[None], (3, 0))
    return F.silu(F.conv1d(wide, w(f"{name}.weight", size, 1, 4), groups=size))[0].T


def olmicro(s, w, tokens):
    eps = s["rms_norm_eps"]

    def gated_delta(name, x):
        heads, wide = s["linear_num_value_heads"], s["linear_value_head_dim"]
        keys, size = s["linear_num_key_heads"], s["linear_key_head_dim"]
        both = {}
        for part, all_sizes in {"q": keys * size, "k": keys * size, "v": heads * wide}.items():
            y = linear(w, f"{name}.{part}_proj", x, all_sizes)
            both[part] = convolve(w, f"{name}.{part}_conv1d", y)
        q, k = (split(both[part], keys).repeat_interleave(heads // keys, 0) for part in "qk")
        v = split(both["v"], heads).float()
        short = lambda x: x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)
        q, k = short(q).float() / math.sqrt(size), short(k).float()
        change = linear(w, f"{name}.b_proj", x, heads).sigmoid() * 2.0
        speed = linear(w, f"{name}.a_proj", x, heads).float() + w(f"{name}.dt_bias", heads).float()
        keep = (-w(f"{name}.A_log", heads).float().exp() * F.softplus(speed)).exp()
        state = torch.zeros(heads, size, wide, device=x.device)
        out = []
        for i in range(len(x)):
            state = state * keep[i, :, None, None]
            known = (k[:, i, None] @ state)[:, 0]
            new = (v[:, i] - known) * change[i, :, None].float()
            state = state + k[:, i, :, None] * new[:, None]
            out.append((q[:, i, None] @ state)[:, 0])
        y = torch.stack(out, 1).to(x.dtype)
        gates = split(linear(w, f"{name}.g_proj", x, heads * wide), heads)
        y = norm(w, f"{name}.o_norm", y, 1e-5) * F.silu(gates.float())
        return linear(w, f"{name}.o_proj", join(y).to(x.dtype), x.shape[-1])

    def usual_attention(name, x):
        heads, few, size = s["num_attention_heads"], s["num_key_value_heads"], s["head_dim"]
        q = split(linear(w, f"{name}.q_proj", x, heads * size), heads)
        k = split(linear(w, f"{name}.k_proj", x, few * size), few)
        v = split(linear(w, f"{name}.v_proj", x, few * size), few)
        q, k = norm(w, f"{name}.q_norm", q, eps), norm(w, f"{name}.k_norm", k, eps)
        y = join(attention(q, k, v)) * linear(w, f"{name}.attn_gate", x, heads * size).sigmoid()
        return linear(w, f"{name}.o_proj", y, x.shape[-1])

    def layer(index, name, x):
        if index == 0:
            x = norm(w, "model.embed_norm", x, s["embedding_norm_eps"])
        y = norm(w, f"{name}.input_layernorm", x, eps)
        if s["layer_types"][index] == "linear_attention":
            y = gated_delta(f"{name}.linear_attn", y)
        else:
            y = usual_attention(f"{name}.self_attn", y)
        x = x + norm(w, f"{name}.post_attention_layernorm", y, eps)
        y = norm(w, f"{name}.ffn_layernorm", x, eps)
        y = gated(w, f"{name}.mlp", y, s["intermediate_size"])
        return x + norm(w, f"{name}.post_feedforward_layernorm", y, eps)

    return decoder(s, w, tokens, layer, s["embed_scale"])


def plamo(s, w, tokens):
    eps, size = s["rms_norm_eps"], s["head_dim"]
    is_new = s["model_type"] == "plamo3"
    count, device = len(tokens), tokens.device
    far = angles(s, count, {"rope_theta": s.get("rope_theta", 10000)}, device)
    near = angles(s, count, {"rope_theta": s.get("rope_local_theta", 10000)}, device)

    def norm_from(name, x, offset):
        return rms_norm(x, eps) * (offset + w(f"{name}.weight", x.shape[-1]))

    def usual_attention(index, name, x):
        heads, few = s["num_attention_heads"], s["num_key_value_heads"]
        sizes = [heads * size, few * size, few * size]
        q, k, v = linear(w, f"{name}.qkv_proj", x, sum(sizes)).split(sizes, -1)
        q, k, v = split(q, heads), split(k, few), split(v, few)
        if is_new:
            q, k = norm_from(f"{name}.q_norm", q, 1.0), norm_from(f"{name}.k_norm", k, 1.0)
            is_far = (index + 1) % s["sliding_window_pattern"] == 0
            window = s["window_size"]
        else:
            q = rms_norm(q, 1e-6) * w(f"{name}.q_weight", heads, size)[:, None]
            k = rms_norm(k, 1e-6) * w(f"{name}.k_weight", few, size)[:, None]
            is_far = index in s.get("full_attention_idx", [])
            window = s["attention_window_size"]
        rope = far if is_far else near
        y = attention(turn(q, rope), turn(k, rope), v, None if is_far else window + 1)
        return linear(w, f"{name}.o_proj", join(y), x.shape[-1])

    def mamba(name, x):
        heads, states = s["mamba_num_heads"], s["mamba_d_state"]
        inner, rank = heads * size, max(64, x.shape[-1] // 16)
        both = linear(w, f"{name}.in_proj", x, 2 * inner).unflatten(-1, (heads, 2 * size))
        gates, y = both.split(size, -1)
        y = convolve(w, f"{name}.conv1d", y.flatten(1))
        parts = linear(w, f"{name}.bcdt_proj", y, rank + 2 * states).split([states, states, rank], -1)
        names = "B_norm_weight", "C_norm_weight", "dt_norm_weight"
        b, c, step = (
            rms_norm(part, eps) * w(f"{name}.{which}", part.shape[-1])
            for part, which in zip(parts, names)
        )
        step = linear(w, f"{name}.dt_proj", step, heads).float() + w(f"{name}.dt_bias", heads).float()
        step = F.softplus(step)
        keep = (-w(f"{name}.A_log", heads).float().exp() * step).exp()
        y, direct = y.unflatten(-1, (heads, size)).float(), w(f"{name}.D", heads).float()
        state = torch.zeros(heads, size, states, device=x.device)
        out = []
        for i in range(len(x)):
            new = step[i, :, None, None] * y[i, :, :, None] * b[i].float()
            state = state * keep[i, :, None, None] + new
            out.append(state @ c[i].float() + direct[:, None] * y[i])
        y = torch.stack(out) * F.silu(gates.float())
        return linear(w, f"{name}.out_proj", y.flatten(1).to(x.dtype), x.shape[-1])

    def layer(index, name, x):
        y = norm_from(f"{name}.pre_mixer_norm", x, 1.0)
        step = s.get("mamba_step", 2)
        if is_new or index % step == step // 2:
            y = usual_attention(index, f"{name}.mixer", y)
        else:
            y = mamba(f"{name}.mixer", y)
        x = x + norm_from(f"{name}.post_mixer_norm", y, 1 / 5)
        y = norm_from(f"{name}.pre_mlp_norm", x, 1.0)
        a, b = linear(w, f"{name}.mlp.gate_up_proj", y, 2 * s["intermediate_size"]).chunk(2, -1)
        y = linear(w, f"{name}.mlp.down_proj", F.silu(a) * b, x.shape[-1])
        return x + norm_from(f"{name}.post_mlp_norm", y, 5**-1.5)

    class Shifted:
        """The last norm also has only the difference to one."""

        def __call__(self, name, *shape):
            weight = w(name, *shape)
            return weight + 1.0 if name == "model.norm.weight" else weight

    names = "model.embed_tokens", "model.layers.layers", "model.norm"
    return decoder(s, Shifted(), tokens, layer, names=names)


SIZES = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=48,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    max_position_embeddings=128,
    rms_norm_eps=1e-6,
    tie_word_embeddings=False,
)
KINDS = ["full_attention", "sliding_attention", "full_attention"]
YARN = dict(rope_type="yarn", factor=4.0, original_max_position_embeddings=32)
WINDOWS = dict(
    num_hidden_layers=3,
    layer_types=KINDS,
    sliding_window=8,
    rope_parameters={
        "full_attention": YARN | dict(rope_theta=10000.0),
        "sliding_attention": dict(rope_type="default", rope_theta=100.0),
    },
)
MINICPM = {name: value for name, value in SIZES.items() if name != "head_dim"} | dict(
    hidden_act="silu",
    dim_model_base=16,
    scale_depth=1.4,
    scale_emb=3,
    rope_theta=10000.0,
)

def start_tokens(s):
    """Tokens that come before each text, for models with learned vectors there"""
    first = s["vocab_size"]
    return torch.arange(first, first + s.get("num_memory_tokens", s.get("param_sink_number", 0)))


def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


def pangu_pro(s, w, tokens):
    """Each layer has learned keys and values before every text. `tokens` has those of
    `start_tokens`, which only hold their places: the text begins at position 0 after them."""
    heads, few, eps = s["num_attention_heads"], s["num_key_value_heads"], s["rms_norm_eps"]
    still, turning, value = s["qk_nope_dim"], s["qk_rope_dim"], s["v_channels"]
    start, size, hidden = s["param_sink_number"], still + turning, s["hidden_size"]
    device = tokens.device
    speeds = 1.0 / s["rope_theta"] ** (torch.arange(0, turning, 2, device=device).float() / turning)
    turns = torch.outer(torch.arange(len(tokens), device=device).float() - start, speeds)

    def turn_pairs(x):
        kind, x = x.dtype, x.float()
        a, b = x[..., 0:turning:2], x[..., 1:turning:2]
        pairs = a * turns.cos() - b * turns.sin(), b * turns.cos() + a * turns.sin()
        return torch.cat((torch.stack(pairs, -1).flatten(-2), x[..., turning:]), -1).to(kind)

    def mixer(name, x):
        sizes = heads * size, few * size, few * value
        q, k, v = linear(w, f"{name}.qkv_proj", x, sum(sizes)).split(sizes, -1)
        q, v = turn_pairs(split(q, heads)), split(v, few)
        k = turn_pairs(norm(w, f"{name}.k_layernorm", split(k, few), eps))
        keys = norm(w, f"{name}.k_layernorm", w(f"{name}.param_sink_key", start, few, size), eps)
        values = w(f"{name}.param_sink_value", start, few, value)
        k = torch.cat((keys.transpose(0, 1), k[:, start:]), 1)
        v = torch.cat((values.transpose(0, 1), v[:, start:]), 1)
        return linear(w, f"{name}.o_proj", join(attention(q, k, v)), hidden)

    def experts(name, x):
        count, inner = s["num_experts"], s["moe_intermediate_size"]
        scores = (x.float() @ w(f"{name}.gate.weight", count, hidden).float().T).sigmoid()
        bias = w(f"{name}.e_score_correction_bias", count).float()
        chosen = (scores + bias).topk(s["num_experts_per_tok"], -1).indices
        shares = scores.gather(-1, chosen)
        shares = shares / shares.sum(-1, keepdim=True) * s["routed_scaling_factor"]
        y = torch.zeros_like(x, dtype=torch.float32)
        for expert in range(count):
            part = gated(w, f"{name}.experts.{expert}", x, inner)
            y += part.float() * (shares * (chosen == expert)).sum(-1, keepdim=True)
        return y.to(x.dtype) + gated(w, f"{name}.shared_experts", x, s["shared_expert_intermediate_size"])

    def layer(index, name, x):
        y = mixer(f"{name}.self_attn", norm(w, f"{name}.input_layernorm", x, eps))
        x = x + norm(w, f"{name}.post_attention_layernorm", y, eps)
        y = norm(w, f"{name}.pre_mlp_layernorm", x, eps)
        if index in s["mlp_only_layers"]:
            y = gated(w, f"{name}.mlp", y, s["intermediate_size"])
        else:
            y = experts(f"{name}.mlp", y)
        return x + norm(w, f"{name}.post_mlp_layernorm", y, eps)

    rows = w("model.embed_tokens.weight", s["vocab_size"], hidden)
    x = F.pad(rows, (0, 0, 0, start))[tokens]
    for index in range(s["num_hidden_layers"]):
        x = layer(index, f"model.layers.{index}", x)
    return norm(w, "model.norm", x, eps) @ w("lm_head.weight", s["vocab_size"], hidden).T


def nemotron_flash(s, w, tokens):
    """`tokens` has those of `start_tokens`, too."""
    hidden, heads, eps = s["hidden_size"], s["num_attention_heads"], s["rms_norm_eps"]
    size, device = hidden // heads, tokens.device
    longer = 2 * s["max_position_embeddings"] / s["orig_max_position_embeddings"] - 1
    base = s["rope_theta"] * longer ** (size / (size - 2))
    ropes = {"full_attention": angles(s, len(tokens), {"rope_theta": base}, device)}

    def delta(name, x):
        q, k, v = (
            split(convolve(w, f"{name}.{part}_conv1d", linear(w, f"{name}.{part}_proj", x, hidden)), heads)
            for part in "qkv"
        )
        q, k, v = unit(q.float()), unit(k.float()), v.float()
        rates = linear(w, f"{name}.b_proj", x, heads).sigmoid().float().T
        table, out = torch.zeros(heads, size, size, device=device), []
        for i in range(len(x)):
            key, rate = k[:, i, :, None], rates[:, i, None, None]
            wrong = v[:, i, None] - key.mT @ table
            table = table + rate * key @ wrong
            out.append((q[:, i, None] @ table)[:, 0])
        y = torch.stack(out, 1).to(x.dtype)
        return linear(w, f"{name}.o_proj", join(norm(w, f"{name}.o_norm", y, 1e-5)), hidden)

    def mamba(name, x):
        part, states = s["mamba2_headdim"], s["mamba_d_state"]
        inner = s["mamba_expand"] * hidden
        count = inner // part
        both = linear(w, f"{name}.in_proj", x, 2 * inner + 2 * states + count)
        gate, y, step = both.split([inner, inner + 2 * states, count], -1)
        wide = F.pad(y.T[None], (3, 0))
        kernel = w(f"{name}.conv1d.weight", y.shape[-1], 1, 4)
        bias = w(f"{name}.conv1d.bias", y.shape[-1])
        y = F.silu(F.conv1d(wide, kernel, bias, groups=y.shape[-1]))[0].T.float()
        y, b, c = y.split([inner, states, states], -1)
        y = y.unflatten(-1, (count, part))
        step = F.softplus(step.float() + w(f"{name}.dt_bias", count).float())
        keep = (-w(f"{name}.A_log", count).float().exp() * step).exp()
        direct = w(f"{name}.D", count).float()[:, None]
        state, out = torch.zeros(count, part, states, device=device), []
        for i in range(len(x)):
            new = step[i, :, None, None] * y[i, :, :, None] * b[i]
            state = state * keep[i, :, None, None] + new
            out.append(state @ c[i] + direct * y[i])
        y = torch.stack(out).flatten(1).to(x.dtype) * F.silu(gate)
        return linear(w, f"{name}.out_proj", norm(w, f"{name}.norm", y, 1e-5), hidden)

    def layer(index, name, x):
        kind = s["layer_types"][index]
        before = "pre_ffn_layernorm" if kind == "f" else "input_layernorm"
        y = norm(w, f"{name}.{before}", x, eps)
        if kind == "f":
            return x + gated(w, f"{name}.ffn", y, int(s["ffn_expand_ratio"] * hidden) // 128 * 128)
        if kind == "a":
            plain = {key: value for key, value in s.items() if key != "layer_types"}
            return x + usual(plain, w, y, f"{name}.self_attn", ropes, index)
        return x + (delta(f"{name}.gla", y) if kind == "deltanet" else mamba(f"{name}.mamba", y))

    shape, start = (s["vocab_size"], hidden), (s["num_memory_tokens"], hidden)
    rows = w("model.embed_tokens.weight", *shape)
    x = torch.cat((rows, w("model.memory_tokens", *start)))[tokens]
    for index in range(s["num_hidden_layers"]):
        x = layer(index, f"model.layers.{index}", x)
    x = norm(w, "model.final_layernorm", x, eps)
    return (x @ rows.T).float() / rows.float().norm(dim=1)


def phi4flash(s, w, tokens):
    hidden, heads, few = s["hidden_size"], s["num_attention_heads"], s["num_key_value_heads"]
    size, middle, eps = hidden // heads, s["num_hidden_layers"] // 2, s["layer_norm_eps"]
    inner, states, rank = 2 * hidden, 16, math.ceil(hidden / 16)
    device, left = tokens.device, {}

    def layer_norm(name, x):
        weight, bias = w(f"{name}.weight", hidden), w(f"{name}.bias", hidden)
        return F.layer_norm(x, (hidden,), weight, bias, eps)

    def mamba(index, name, x):
        if index > middle:
            y = F.silu(linear(w, f"{name}.in_proj", x, inner)) * left["values"]
            return linear(w, f"{name}.out_proj", y, hidden)
        y, gate = linear(w, f"{name}.in_proj", x, 2 * inner).chunk(2, -1)
        kernel, bias = w(f"{name}.conv1d.weight", inner, 1, 4), w(f"{name}.conv1d.bias", inner)
        y = F.silu(F.conv1d(F.pad(y.T[None], (3, 0)), kernel, bias, groups=inner))[0].T
        sizes = [rank, states, states]
        step, b, c = linear(w, f"{name}.x_proj", y, sum(sizes)).split(sizes, -1)
        step = (step @ w(f"{name}.dt_proj.weight", inner, rank).T).float()
        step = F.softplus(step + w(f"{name}.dt_proj.bias", inner).float())
        speed = -w(f"{name}.A_log", inner, states).float().exp()
        state, out = torch.zeros(inner, states, device=device), []
        b, c, y = b.float(), c.float(), y.float()
        for i in range(len(x)):
            state = state * (step[i, :, None] * speed).exp() + step[i, :, None] * b[i] * y[i, :, None]
            out.append(state @ c[i])
        y = (torch.stack(out) + w(f"{name}.D", inner).float() * y).to(x.dtype)
        left["values"] = y
        return linear(w, f"{name}.out_proj", F.silu(gate) * y, hidden)

    def differential(index, name, x):
        """Heads come in pairs, and the second one finds noise."""
        sizes = [hidden] + [few * size] * 2 * (index <= middle + 1)
        q, *rest = linear(w, f"{name}.Wqkv", x, sum(sizes), True).split(sizes, -1)
        q = split(q, heads)
        if rest:
            left["keys"] = split(rest[0], few), split(rest[1], few // 2)
        k, v = left["keys"]
        window = s["sliding_window"] if index < middle else None
        found, noise = (attention(q[i::2], k[i::2], v, window) for i in range(2))
        name_of = f"{name}.inner_cross_attn"
        q1, k1, q2, k2 = (w(f"{name_of}.lambda_{part}", size).float() for part in ("q1", "k1", "q2", "k2"))
        start = 0.8 - 0.6 * math.exp(-0.3 * index)
        much = (q1 * k1).sum().exp() - (q2 * k2).sum().exp() + start
        y = norm(w, f"{name_of}.subln", found - much.to(x.dtype) * noise, 1e-5) * (1 - start)
        return linear(w, f"{name}.out_proj", join(y), hidden, True)

    x = w("model.embed_tokens.weight", s["vocab_size"], hidden)[tokens]
    for index in range(s["num_hidden_layers"]):
        name = f"model.layers.{index}"
        mixer = differential if index % 2 else mamba
        x = x + mixer(index, f"{name}.attn", layer_norm(f"{name}.input_layernorm", x))
        y = layer_norm(f"{name}.post_attention_layernorm", x)
        gate, y = linear(w, f"{name}.mlp.fc1", y, 2 * s["intermediate_size"]).chunk(2, -1)
        x = x + linear(w, f"{name}.mlp.fc2", F.silu(gate) * y, hidden)
    return layer_norm("model.final_layernorm", x) @ w("model.embed_tokens.weight", s["vocab_size"], hidden).T


def raon1(s, w, tokens):
    hidden, heads, eps = s["hidden_size"], s["num_attention_heads"], s["rms_norm_eps"]
    count, linears, layers = s["raon_mhc_streams"], s["rda_config"], s["num_hidden_layers"]
    far = (count - 1) ** 2
    basis = torch.zeros(count, count - 1, device=tokens.device)
    for k in range(1, count):
        basis[:k, k - 1], basis[k, k - 1] = 1.0, -float(k)
        basis[:, k - 1] /= math.sqrt(k * (k + 1.0))
    same = torch.eye(count, device=tokens.device)
    center = 0.5 * (same + 1.0 / count)

    def through(name, x, part):
        """`x` has several streams, and each part says how to use them."""
        flat = x.flatten(1)
        sizes = {"phi_pre": count, "phi_post": count, "res.phi_z": far}
        rows = torch.cat([w(f"{name}.{key}", size, flat.shape[1]) for key, size in sizes.items()])
        length = torch.rsqrt(flat.float().pow(2).mean(-1, keepdim=True) + 1e-5)
        pre, post, mix = ((flat @ rows.T).float() * length).split([count, count, far], -1)
        pre = pre * w(f"{name}.alpha_pre").float() + w(f"{name}.b_pre", count).float()
        post = post * w(f"{name}.alpha_post").float() + w(f"{name}.b_post", count).float()
        mix = mix * w(f"{name}.res.alpha_z").float() + w(f"{name}.res.b_z", far).float()
        change = basis @ mix.reshape(-1, count - 1, count - 1) @ basis.T
        most = (-change / center).amax((-2, -1)).clamp_min(0.0)
        share = w(f"{name}.res.eta").float().sigmoid()
        mix = (1 - share) * same + share * (center + change / (1 + most)[:, None, None])
        y = part((pre.sigmoid()[:, None] @ x.float())[:, 0].to(x.dtype))
        y = 2.0 * post.sigmoid()[..., None] * y.float()[:, None]
        return (mix @ x.float() + y).to(x.dtype)

    def delta(name, x):
        heads, size = linears["num_heads"], linears["head_dim"]
        wide = heads * size

        def convolved(part):
            y = F.pad(linear(w, f"{name}.{part}_proj", x, wide).T[None], (3, 0))
            weight = w(f"{name}.{part}_conv1d.weight", wide, 4)[:, None]
            return split(F.silu(F.conv1d(y, weight, groups=wide))[0].T, heads).float()

        q, k, v = (convolved(part) for part in "qkv")
        q, k = F.normalize(q, dim=-1, eps=1e-6) / math.sqrt(size), F.normalize(k, dim=-1, eps=1e-6)
        fade = linear(w, f"{name}.f_b_proj", linear(w, f"{name}.f_a_proj", x, s["rda_decay_rank"]), wide)
        fade = split(fade.float() + w(f"{name}.dt_bias", wide).float(), heads)
        fade = fade * w(f"{name}.A_log", heads).float().exp()[:, None, None]
        keep = (linears["gate_lower_bound"] * fade.sigmoid()).exp()
        learn = linear(w, f"{name}.b_proj", x, heads).float().T
        write = learn + linear(w, f"{name}.rda_w_proj", x, heads).float().T
        v = v * (F.logsigmoid(write) - F.logsigmoid(learn)).exp()[..., None]
        table, out = torch.zeros(heads, size, size, device=x.device), []
        for i in range(len(x)):
            table = table * keep[:, i, :, None]
            key = k[:, i, :, None]
            table = table + learn[:, i, None, None].sigmoid() * key @ (v[:, i, None] - key.mT @ table)
            out.append((q[:, i, None] @ table)[:, 0])
        y = norm(w, f"{name}.o_norm", torch.stack(out, 1).to(x.dtype), eps)
        y = join(y) * linear(w, f"{name}.g_proj", x, wide).sigmoid()
        return linear(w, f"{name}.o_proj", y, hidden)

    def latent(name, x):
        still, shared, size = s["qk_nope_head_dim"], s["qk_rope_head_dim"], s["v_head_dim"]
        few, rank = s["q_lora_rank"], s["kv_lora_rank"]
        q = norm(w, f"{name}.q_a_layernorm", linear(w, f"{name}.q_a_proj", x, few), 1e-6)
        q = split(linear(w, f"{name}.q_b_proj", q, heads * (still + shared)), heads)
        both, k = linear(w, f"{name}.kv_a_proj_with_mqa", x, rank + shared).split([rank, shared], -1)
        both = norm(w, f"{name}.kv_a_layernorm", both, 1e-6)
        both = split(linear(w, f"{name}.kv_b_proj", both, heads * (still + size)), heads)
        k = torch.cat((both[..., :still], k.expand(heads, -1, -1)), -1)
        y = join(attention(q, k, both[..., still:]))
        y = y * linear(w, f"{name}.g_proj", x, heads * size).sigmoid()
        return linear(w, f"{name}.o_proj", y, hidden)

    def of_layers(name, start, size):
        """A part for each layer, from the token and from its embedding"""
        extra = (start @ w(f"{name}.embedding_projection", layers * size, hidden).T).unflatten(-1, (layers, size))
        extra = norm(w, f"{name}.projection_norm", extra, eps)
        known = w(f"{name}.table", s["vocab_size"], layers * size)[tokens].reshape(extra.shape)
        return (extra + known * math.sqrt(size)) / math.sqrt(2)

    def situ(x):
        """SiLU where neither the gates nor the values can get large"""
        most = s["activation_situ_beta"]
        return most * torch.tanh(x / most) * x.sigmoid()

    def feed_forward(name, x, inner):
        if s["hidden_act"] == "silu":
            return gated(w, name, x, inner)
        gate, y = (linear(w, f"{name}.{part}_proj", x, inner).float() for part in ("gate", "up"))
        most = s["activation_situ_linear_beta"]
        y = situ(gate) * most * torch.tanh(y / most)
        return linear(w, f"{name}.down_proj", y.to(x.dtype), hidden)

    def experts(index, x):
        name, many, inner = f"model.layers.{index}.moe", s["num_experts"], s["moe_intermediate_size"]
        scores = (x.float() @ w(f"{name}.gate.weight", many, hidden).float().T).sigmoid()
        better = w(f"{name}.gate.e_score_correction_bias", many, exact=True).float()
        best = (scores + better).topk(s["num_experts_per_token"]).indices
        shares = scores.gather(1, best)
        shares = shares / (shares.sum(-1, keepdim=True) + 1e-20) * s["routed_scaling_factor"]
        y = torch.zeros_like(x, dtype=torch.float32)
        for i in range(many):
            row, place = (best == i).nonzero(as_tuple=True)
            one = feed_forward(f"{name}.experts.{i}", x[row], inner)
            y.index_add_(0, row, one.float() * shares[row, place, None])
        y = y.to(x.dtype) + feed_forward(f"{name}.shared_experts", x, inner * s["num_shared_experts"])
        effort = s["reasoning_effort_steering"]
        if index in effort["layers"]:
            change = w(f"{name}.reasoning_effort_steering", hidden, exact=True).float()
            y = (y.float() + effort["alpha"][effort["default"]] * change).to(x.dtype)
        return y

    start = w("model.embed_tokens.weight", s["vocab_size"], hidden)[tokens]
    size = s.get("per_layer_embedding_dim")
    if size:
        extra = of_layers("model.per_layer_inputs", start, size)
    x = start[:, None].repeat(1, count, 1)
    for index in range(layers):
        name = f"model.layers.{index}"
        mixer = delta if index + 1 in linears["rda_layers"] else latent

        def first(x):
            return mixer(f"{name}.self_attn", norm(w, f"{name}.input_layernorm", x, eps))

        def second(x):
            y = norm(w, f"{name}.post_attention_layernorm", x, eps)
            if index >= s.get("first_k_dense_replace", layers):
                return experts(index, y)
            return feed_forward(f"{name}.mlp", y, s["intermediate_size"])

        x = through(f"{name}.self_attn_raon_mhc", x, first)
        x = through(f"{name}.mlp_raon_mhc", x, second)
        if not size:
            continue
        part = f"{name}.per_layer_input_gate"
        gate = F.gelu(x.float().mean(1).to(x.dtype) @ w(f"{part}.gate", size, hidden).T, approximate="tanh")
        y = (gate * extra[:, index]) @ w(f"{part}.projection", hidden, size).T
        x = x + norm(w, f"{part}.output_norm", y, eps)[:, None]
    x = norm(w, "model.norm", x.float().mean(1).to(x.dtype), eps)
    table = "model.embed_tokens" if s.get("tie_word_embeddings", True) else "lm_head"
    return x @ w(f"{table}.weight", s["vocab_size"], hidden).T


def olala(s, w, tokens):
    hidden, eps, count = s["hidden_size"], s["norm_epsilon"], len(tokens)
    squares = lambda x: F.relu(x).square()

    def normed(name, x):
        return (rms_norm(x, eps) * (1.0 + w(f"{name}.norm.weight", x.shape[-1]))).to(x.dtype)

    def mamba(name, x):
        """Each token writes `many` pairs of a key and a value into the table of each head,
        and a part of them again at the next token."""
        kind, size, dim, many = x.dtype, s["mamba_headdim"], s["mamba_d_state"], s["mamba_mimo_dim"]
        heads, turns = 2 * hidden // size, dim // 4
        exact = lambda part, *shape: w(f"{name}.{part}", *shape, exact=True).float()
        each = linear(w, f"{name}.in_proj", x, heads * (2 * size + 3)).unflatten(-1, (heads, -1)).float()
        z, x_, (dt, fade, new) = each[..., :size], each[..., size : 2 * size], each[..., 2 * size :].unbind(-1)
        shared = linear(w, f"{name}.in_proj_dyn", x, 2 * many * dim + turns)
        k, q, angle = shared.split([many * dim, many * dim, turns], -1)
        k = normed(f"{name}.B_norm", k.unflatten(-1, (many, dim))).float()
        q = normed(f"{name}.C_norm", q.unflatten(-1, (many, dim))).float()
        k = k[:, None] + exact("B_bias", heads, many, dim)
        q = q[:, None] + exact("C_bias", heads, many, dim)
        dt = F.softplus(dt + exact("dt_bias", heads))
        keep = (-F.softplus(fade).clamp_min(1e-4) * dt).exp()
        angle = (angle.float().tanh()[:, None] * dt[..., None] * math.pi).cumsum(0)[:, :, None]

        def turned(x):
            a, b, half = x[..., :turns], x[..., dim // 2 : dim // 2 + turns], dim // 2
            first = a * angle.cos() - b * angle.sin()
            second = a * angle.sin() + b * angle.cos()
            return torch.cat((first, x[..., turns:half], second, x[..., half + turns :]), -1)

        q, k = turned(q), turned(k)
        v = x_[:, :, None] * exact("in_proj_mimo_x", heads, many, size)
        now, later = new.sigmoid() * dt, (1 - new.sigmoid()) * dt
        table, out = torch.zeros(heads, dim, size, device=x.device), []
        pair = torch.zeros_like(table)
        for i in range(count):
            table = keep[i, :, None, None] * (table + later[i, :, None, None] * pair)
            pair = k[i].mT @ v[i]
            table = table + now[i, :, None, None] * pair
            out.append(q[i] @ table)
        y = torch.stack(out) + exact("D", heads)[:, None, None] * v
        y = y * F.silu(z[:, :, None] * exact("in_proj_mimo_z", heads, many, size))
        return (y * exact("out_proj_mimo", heads, many, size)).sum(2).flatten(1).to(kind)

    def differential(name, x):
        heads, size, rank = s["num_attention_heads"], s["head_dim"], s["tpa_rank"]
        few = heads - s["num_signal_heads_diff"]
        each = heads // few
        q = split(linear(w, f"{name}.mixer.c_q", x, heads * size), heads)

        def product(part):
            a = linear(w, f"{name}.mixer.W_A_{part}", x, few * rank).unflatten(-1, (few, rank))
            b = linear(w, f"{name}.mixer.W_B_{part}", x, rank * size).unflatten(-1, (rank, size))
            y = a @ b / rank
            share = linear(w, f"{name}.mixer.shift_proj_{part}", x, few).float().sigmoid().to(x.dtype)
            share = torch.cat((torch.zeros_like(share[:1]), share[1:]))[..., None]
            last = torch.cat((torch.zeros_like(y[:1]), y[:-1]))
            return (share * last + (1 - share) * y).transpose(0, 1)

        k, v, window = product("k"), product("v"), s["slw_wsize"]
        q, k = normed(f"{name}.mixer.q_norm", q), normed(f"{name}.mixer.k_norm", k)
        place = torch.arange(1, count + 1, device=x.device).float().clamp_max(window).log()
        scale = w(f"{name}.mixer.softmax_scaler", heads, exact=True).float()
        q = (q.float() * scale[:, None, None] * place[:, None]).to(x.dtype)
        k, v = k.repeat_interleave(each, 0).float(), v.repeat_interleave(each, 0).float()
        limit, far = s["softcap_attn"], torch.arange(count, device=x.device)
        far = far[:, None] - far
        y = []
        for q, k, v in zip(q.float(), k, v):  # One head at a time needs less memory.
            scores = ((q @ k.T / size) / limit).tanh() * limit
            scores = scores.masked_fill((far < 0) | (far > window), -torch.inf)
            y.append(scores.softmax(-1) @ v)
        y = torch.stack(y).to(x.dtype).transpose(0, 1).unflatten(1, (few, each))
        noise = linear(w, f"{name}.mixer.lambda_proj", x, few).sigmoid()[..., None, None]
        y = (y[:, :, :-1] - noise * y[:, :, -1:]).flatten(1)
        return y * F.silu(linear(w, f"{name}.gate_proj", x, y.shape[-1]) + 1.15)

    def experts(name, x):
        many, size, inner = s["moe_num_routed_experts"], s["moe_routed_input_dim"], s["moe_routed_intermediate_size"]
        scores = (x.float() @ w(f"{name}.moe_gate.weight", many, hidden, exact=True).float().T).sigmoid()
        best = (scores + w(f"{name}.expert_bias", many, exact=True).float()).topk(s["moe_num_active_experts"]).indices
        shares = scores.gather(1, best)
        shares = (shares / shares.sum(-1, keepdim=True) * s["moe_routed_scaling_factor"]).to(x.dtype)
        down = linear(w, f"{name}.down_proj", x, size)
        first = w(f"{name}.experts.experts.weight", many, inner, size)
        second = w(f"{name}.experts.output_experts.weight", many, size, inner)
        y = torch.zeros_like(down, dtype=torch.float32)
        for i in best.unique():
            row, place = (best == i).nonzero(as_tuple=True)
            one = squares(down[row] @ first[i].T) @ second[i].T
            y.index_add_(0, row, one.float() * shares[row, place, None].float())
        y = linear(w, f"{name}.up_proj", y.to(x.dtype), hidden)
        name, inner = f"{name}.shared_experts", s["moe_shared_intermediate_size"]
        return y + linear(w, f"{name}.fc_2", squares(linear(w, f"{name}.fc_1", x, inner)), hidden)

    def along(name, index, x, y):
        """Turns `x` towards `y`, and keeps its length."""
        kind, x, y = x.dtype, x.float(), y.float()
        y = y - (x * y).sum(-1, keepdim=True) / x.square().sum(-1, keepdim=True) * x
        size, length = (one.norm(dim=-1, keepdim=True) for one in (y, x))
        most = math.pi / 4
        far = (size / length).clamp(max=most) * w(f"{name}.scale", exact=True) + w(f"{name}.bias", exact=True)
        far = (far / (index + 1)).clamp(max=most)
        return (x * far.cos() + y / size * length * far.sin()).to(kind)

    x = F.normalize(w("model.embedding.weight", s["vocab_size"], hidden)[tokens], dim=-1)
    for index, kind in enumerate(s["layers_config"]):
        name = f"model.layers.{index}"
        y = mamba(f"{name}.mixer", x) if kind == "M" else differential(name, x)
        y = linear(w, f"{name}.mixer_proj", y, hidden)
        x = along(f"{name}.geodesic_mixer", index, x, y)
        x = along(f"{name}.geodesic_mlp", index, x, experts(f"{name}.mlp", x))
    return x @ w("lm_head.weight", s["vocab_size"], hidden).T


def sage_ncp(s, w, tokens):
    hidden, eps, each = s["hidden_size"], s["layernorm_epsilon"], s["chunk_size"]
    device, block = tokens.device, s["self_mudd_block_size"]

    def scaled(name, x, eps=eps, row=None):
        """The files have what is added to 1."""
        shape = [x.shape[-1]] if row is None else [4 if row >= 0 else 1, x.shape[-1]]
        weight = w(name, *shape)
        weight = weight if row is None else weight[max(row, 0)]
        return (rms_norm(x.float(), eps) * (1 + weight.float())).to(x.dtype)

    def delta(name, q, k, v):
        few, heads = s["linear_num_key_heads"], s["linear_num_value_heads"]
        size, width = s["linear_key_head_dim"], s["linear_value_head_dim"]
        sizes = [few * size] * 2 + [heads * width] * 2 + [heads] * 2
        parts = w(f"{name}.in_proj.weight", sum(sizes), hidden).split(sizes)
        q, k, v, gate, learn, forget = (x @ part.T for x, part in zip([q, k, v, q, q, q], parts))
        q, k, v = convolve(w, f"{name}.conv1d", torch.cat((q, k, v), -1)).split(sizes[:3], -1)
        q, k = (unit(split(x, few).float()).repeat_interleave(heads // few, 0) for x in (q, k))
        v, learn = split(v, heads).float(), learn.sigmoid().float().T
        speed = w(f"{name}.A_log", heads).float().exp()
        keep = (-speed * F.softplus(forget.float() + w(f"{name}.dt_bias", heads))).exp().T
        table, out = torch.zeros(heads, size, width, device=device), []
        for i in range(len(gate)):
            table, key = table * keep[:, i, None, None], k[:, i, :, None]
            wrong = v[:, i, None] - key.mT @ table
            table = table + learn[:, i, None, None] * key @ wrong
            out.append((q[:, i, None] @ table)[:, 0] / math.sqrt(size))
        y = scaled(f"{name}.out_norm.weight", torch.stack(out, 1).to(gate.dtype))
        return linear(w, f"{name}.out_proj", join(y * F.silu(split(gate, heads))), hidden)

    def latent(name, q, k, _):
        heads, still, size = s["num_attention_heads"], s["qk_head_dim"], s["qk_pos_emb_head_dim"]
        few, width = s["kv_lora_rank"], s["v_head_dim"]
        q = scaled(f"{name}.q_norm.weight", linear(w, f"{name}.q_down", q, s["q_lora_rank"]))
        q = split(linear(w, f"{name}.q_up", q, heads * (still + size)), heads)
        k, places = linear(w, f"{name}.kv_down", k, few + size).split([few, size], -1)
        k = scaled(f"{name}.kv_norm.weight", k)
        k, v = split(linear(w, f"{name}.kv_up", k, heads * (still + width)), heads).split([still, width], -1)
        rope = s["rope_parameters"] | {"rope_theta": s["rotary_base"], "partial_rotary_factor": 1.0}
        rope = angles(s | {"head_dim": size, "hidden_size": size * heads}, len(q[0]), rope, device)

        def turned(name, x):
            # Pairs are next to each other in the file.
            x = norm(w, name, x, eps)
            return turn(torch.cat((x[..., ::2], x[..., 1::2]), -1), rope)

        q, turning = q.split([still, size], -1)
        q = torch.cat((norm(w, f"{name}.q_content_norm", q, eps), turned(f"{name}.q_pos_norm", turning)), -1)
        places = turned(f"{name}.k_pos_norm", places[None]).expand(heads, -1, -1)
        k = torch.cat((norm(w, f"{name}.k_content_norm", k, eps), places), -1)
        return linear(w, f"{name}.out_proj", join(attention(q, k, v)), hidden)

    def choose(name, x, roles, count):
        """How much of each source each of the four rows gets"""
        y = F.gelu(linear(w, f"{name}.router_w1", x, roles * count))
        y = linear(w, f"{name}.router_w2", y, roles * count)
        return lambda static: (y + w(static, roles, count).flatten()).unflatten(-1, (roles, count)).softmax(-1)

    def mixed(name, sources, shares):
        sources = torch.stack([scaled(name, x) for x in sources], 1)
        return (shares.to(sources.dtype) @ sources).unbind(1)

    def stack(stage, x, banks=(), concept=None):
        depth, rows, history, all_rows = s[f"{stage}_layers"], [x] * 4, [x], []
        for index in range(depth):
            name = f"model.{stage}.layers.{index}"
            inputs = [scaled(f"{name}.input_norm.weight", row) for row in rows[:3]]
            mixer = latent if index % 4 == 3 else delta
            y = scaled(f"{name}.self_attn_output_norm.weight", mixer(f"{name}.attention", *inputs))
            x = rows[3] + y
            y = scaled(f"{name}.post_norm.weight", x)
            gate, y = linear(w, f"{name}.fc1", y, 2 * s["intermediate_size"]).chunk(2, -1)
            y = linear(w, f"{name}.fc2", F.silu(gate) * y, hidden)
            x = x + scaled(f"{name}.mlp_output_norm.weight", y)
            all_rows.append(x)

            name = f"model.mudd.routes.{stage}.{index}"
            sources, roles = [*history, x], 1 if index + 1 == depth else 4
            shares = choose(name, scaled(f"{name}.router_norm.weight", x), roles, len(sources))
            new = mixed(f"{name}.source_norm.weight", sources, shares(f"{name}.static_weight"))
            place = (lambda role: role) if roles == 4 else (lambda role: -1)
            rows = [x + scaled(f"{name}.post_norm", y, row=place(i)) for i, y in enumerate(new)]
            rows = rows if roles == 4 else rows * 4
            for group, bank in enumerate(banks):
                name = f"model.{stage}.cross_route_groups.{group}.{index}"
                shares = choose(name, scaled(f"{name}.router_norm_weight", x), 4, len(bank))
                new = mixed(f"{name}.source_norm_weight", bank, shares(f"{name}.static_logits"))
                gates = w(f"{name}.gate_param", 4).tanh()
                new = [scaled(f"{name}.post_norm_weight", y, row=i) for i, y in enumerate(new)]
                rows = [row + gate * y for row, gate, y in zip(rows, gates, new)]
            if concept is not None:
                name = f"model.decoder.concept_routes.{index}"
                y = scaled(f"{name}.norm.weight", concept, s["concept_route_epsilon"])
                rows = [row + y * w(f"{name}.final_diag", hidden) for row in rows]
            if index % block == block - 1:
                history.append(x)
        return scaled(f"model.{stage}.final_norm.weight", rows[3]), all_rows[block - 1 :: block]

    def pooled(x):
        """One row for each group of tokens that is complete"""
        return x[: len(x) // each * each].unflatten(0, (-1, each)).mean(1)

    def spread(x):
        """Each token gets the last row that is complete, if there is one."""
        return F.pad(x.repeat_interleave(each, 0), (0, 0, each - 1, each))[: len(tokens)]

    x = w("model.embed_tokens.weight", s["vocab_size"], hidden)[tokens]
    y, sources = stack("encoder", x)
    sources = [x, *sources]
    groups = pooled(y)
    concept, of_groups = stack("predictor", groups, [[pooled(x) for x in sources]])
    count, entries = s["num_codebooks"], s["codebook_size"]
    concept = torch.cat(
        [
            linear(w, f"model.prediction_heads.{i}", concept, entries, True)
            @ w(f"model.codebooks.{i}", entries, hidden // count)
            for i in range(count)
        ],
        -1,
    )
    concept = spread(concept)
    added = norm(w, "model.fusion_repeated_norm", concept, eps) * w("model.fusion_alpha")
    y = norm(w, "model.fusion_encoder_norm", y, eps) + added
    banks = [sources, [spread(x) for x in (groups, *of_groups)]]
    y, _ = stack("decoder", y, banks, concept)
    return y @ w("lm_head.weight", s["vocab_size"], hidden).T


def dory2(s, w, tokens):
    hidden, eps, size = s["hidden_size"], s["rms_norm_eps"], s["loop_conditioning_hidden_size"]
    rank, device = s["loop_adapter_rank"], tokens.device
    first, repeated = s["n_input_layers"], s["n_recurrent_layers"]

    def product(name, x):
        """A gated delta net that changes its table several times for each token"""
        few, heads, many = (s[f"linear_num_{part}"] for part in ("key_heads", "value_heads", "householder"))
        dim, width = s["linear_key_head_dim"], s["linear_value_head_dim"]
        sizes = [many * heads * width, many * few * dim, few * dim]
        parts = [linear(w, f"{name}.{part}_proj", x, size) for part, size in zip("vkq", sizes)]
        v, k, q = convolve(w, f"{name}.conv1d", torch.cat(parts, -1)).split(sizes, -1)
        v = v.unflatten(-1, (many, heads, width)).float()
        k = unit(k.unflatten(-1, (many, few, dim)).float()).repeat_interleave(heads // few, 2)
        q = unit(q.unflatten(-1, (few, dim)).float()).repeat_interleave(heads // few, 1)
        learn = linear(w, f"{name}.b_proj", x, many * heads).unflatten(-1, (many, heads)).float().sigmoid()
        forget = linear(w, f"{name}.a_proj", x, heads).float() + w(f"{name}.dt_bias", heads).float()
        keep = (-w(f"{name}.A_log", heads).float().exp() * F.softplus(forget)).exp()
        table, out = torch.zeros(heads, dim, width, device=device), []
        for i in range(len(x)):
            table = table * keep[i, :, None, None]
            for j in range(many):
                key = k[i, j, :, :, None]
                wrong = v[i, j, :, None] - key.mT @ table
                table = table + learn[i, j, :, None, None] * key @ wrong
            out.append((q[i, :, None] @ table).flatten() / math.sqrt(dim))
        y = torch.stack(out).to(x.dtype) * F.silu(linear(w, f"{name}.z_proj", x, heads * width))
        return linear(w, f"{name}.out_proj", norm(w, f"{name}.norm", y, eps, few), hidden)

    def mixer(kind, name, x):
        if kind == "linear_attention":
            return product(name, x)
        if kind == "mlp":
            y = linear(w, f"{name}.up_proj", x, s["intermediate_size"])
            return linear(w, f"{name}.down_proj", F.relu(y).square(), hidden)
        heads, few = s["num_attention_heads"], s["num_key_value_heads"]
        q, k, v = (
            split(linear(w, f"{name}.{part}_proj", x, count * s["head_dim"]), count)
            for part, count in (("q", heads), ("k", few), ("v", few))
        )
        return linear(w, f"{name}.o_proj", join(attention(q, k, v)), hidden)

    def numbers(name, where, out=hidden):
        return linear(w, name, where, out, True)

    def layer(index, x, where=None):
        name = f"model.layers.{index}"
        y = norm(w, f"{name}.norm", x, eps)
        if where is not None:
            part = f"{name}.loop_conditioning"
            y = (1 + numbers(f"{part}.gamma_head", where)) * y + numbers(f"{part}.beta_head", where)
            low = numbers(f"{part}.adapter_gate", where, rank) * linear(w, f"{part}.down_proj", y, rank)
            y = y + linear(w, f"{part}.up_proj", low, hidden)
        y = mixer(s["layer_types"][index], f"{name}.mixer", y)
        return x + y * (1 if where is None else 1 + numbers(f"{part}.gate_head", where))

    def place(done, all_of_them):
        """Says how far the model is, and how often its middle runs"""
        speeds = (-math.log(100.0) * torch.arange(size // 2, device=device).float() / (size // 2)).exp()
        turns = [value * speeds * 100.0 for value in (done, all_of_them)]
        y = torch.cat([f(turn) for turn in turns for f in (torch.cos, torch.sin)])
        y = F.silu(numbers("model.loop_conditioner.mlp.0", y.to(x.dtype), size))
        return numbers("model.loop_conditioner.mlp.2", y, size)

    x = w("model.embed_tokens.weight", s["vocab_size"], hidden)[tokens]
    for index in range(first):
        x = layer(index, x)
    start = state = x
    loops, most = s["n_recurrent_loops"], s["loop_conditioning_max_loops"]
    for loop in range(loops):
        where = place((loop + 1) / loops, min(loops, most) / most)
        both = x = state + start
        if loop:
            x = (1 + numbers("model.loop_seam.entry_gamma", where)) * norm(w, "model.loop_seam.entry_norm", x, eps)
            x = x + numbers("model.loop_seam.entry_beta", where)
            x = x + numbers("model.loop_seam.input_mix", where) * start
        for index in range(first, first + repeated):
            x = layer(index, x, where)
        rate = linear(w, "model.state_update.proj", both, hidden, True).sigmoid()
        rate = rate * F.softplus(w("model.state_update.base_alpha_raw", hidden))
        rate = rate * ((loop == 0) + numbers("model.loop_seam.exit_gate", where))
        state = state + rate * (x - state)
    x = state
    for index in range(first + repeated, s["num_hidden_layers"]):
        x = layer(index, x, place(1.0, min(loops, most) / most))
    return norm(w, "model.norm_f", x, eps) @ w("lm_head.weight", s["vocab_size"], hidden).T


def deepseek(s, w, device, count, most=None, normed=None, factors=(1.0, 1.0), gates=None):
    """Attention with compressed keys and values, and experts"""
    hidden, heads = s["hidden_size"], s["num_attention_heads"]
    still, turning, size = s["qk_nope_head_dim"], s["qk_rope_head_dim"], s["v_head_dim"]
    scaling = s["rope_scaling"]
    # Here, YaRN changes how large the scores are, and not the rotation.
    rope = {key: value for key, value in scaling.items() if not key.startswith("mscale")}
    rope = rope | dict(rope_type=rope.pop("type"), attention_factor=1.0)
    turns = angles(s | dict(head_dim=turning), count, rope, device)
    much = 0.1 * scaling["mscale_all_dim"] * math.log(scaling["factor"]) + 1
    normed = normed or (lambda name, x: norm(w, name, x, 1e-6))

    def rotate(x):
        """The two values of a pair are next to each other."""
        return turn(torch.cat((x[..., ::2], x[..., 1::2]), -1), turns)

    def latent(name, x):
        q = normed(f"{name}.q_a_layernorm", linear(w, f"{name}.q_a_proj", x, s["q_lora_rank"]))
        q = split(linear(w, f"{name}.q_b_proj", factors[0] * q, heads * (still + turning)), heads)
        rank = s["kv_lora_rank"]
        both, k = linear(w, f"{name}.kv_a_proj_with_mqa", x, rank + turning).split([rank, turning], -1)
        both = factors[1] * normed(f"{name}.kv_a_layernorm", both)
        both = split(linear(w, f"{name}.kv_b_proj", both, heads * (still + size)), heads)
        q = torch.cat((q[..., :still], rotate(q[..., still:])), -1)
        k = torch.cat((both[..., :still], rotate(k[None]).expand(heads, -1, -1)), -1)
        y = join(attention(q * much**2, k, both[..., still:]))
        if gates:
            y = y * linear(w, f"{name}.{gates}", x, heads * size).sigmoid()
        return linear(w, f"{name}.o_proj", y, hidden)

    def expert(name, x, inner):
        if not most:
            return gated(w, name, x, inner)
        gate, y = (linear(w, f"{name}.{part}_proj", x, inner) for part in ("gate", "up"))
        return linear(w, f"{name}.down_proj", F.silu(gate.clamp(max=most)) * y.clamp(-most, most), hidden)

    def feed_forward(index, name, x):
        if index < s["first_k_dense_replace"]:
            return expert(name, x, s["intermediate_size"])
        many, inner = s["n_routed_experts"], s["moe_intermediate_size"]
        scores = (x.float() @ w(f"{name}.gate.weight", many, hidden).float().T).sigmoid()
        better = w(f"{name}.gate.e_score_correction_bias", many, exact=True).float()
        best = (scores + better).topk(s["num_experts_per_tok"]).indices
        shares = scores.gather(1, best)
        shares = shares / (shares.sum(-1, keepdim=True) + 1e-20) * s["routed_scaling_factor"]
        y = torch.zeros_like(x, dtype=torch.float32)
        for i in range(many):
            row, place = (best == i).nonzero(as_tuple=True)
            one = expert(f"{name}.experts.{i}", x[row], inner)
            y.index_add_(0, row, one.float() * shares[row, place, None])
        return y.to(x.dtype) + expert(f"{name}.shared_experts", x, inner * s["n_shared_experts"])

    return latent, feed_forward


def gigachat4(s, w, tokens):
    hidden, eps = s["hidden_size"], s["rms_norm_eps"]

    def normed(name, x):
        """The norm decides by itself how much of each value to keep."""
        y = norm(w, name, x, eps)
        gate = linear(w, f"{name}.gate_down_projection", F.silu(linear(w, f"{name}.gate_up_projection", y, 16)), x.shape[-1])
        return y * s["layernorm_gating_weight"] * gate.sigmoid()

    factors = [math.sqrt(hidden / s[key]) for key in ("q_lora_rank", "kv_lora_rank")]
    options = dict(most=s["swiglu_limit"], normed=normed, factors=factors, gates="gate_proj")
    latent, feed_forward = deepseek(s, w, tokens.device, len(tokens), **options)

    def product(name, x):
        """A gated delta net. In its input, everything for one key head is next to each other."""
        few, heads = s["linear_num_key_heads"], s["linear_num_value_heads"]
        dim, width, each = s["linear_key_head_dim"], s["linear_value_head_dim"], heads // few
        sizes = [dim, dim, each * width, each * width]
        y = linear(w, f"{name}.in_proj_qkvz", x, few * sum(sizes)).unflatten(-1, (few, -1))
        q, k, v, gate = (part.flatten(1) for part in y.split(sizes, -1))
        y = linear(w, f"{name}.in_proj_ba", x, 2 * heads).unflatten(-1, (few, -1))
        learn, forget = (part.flatten(1).float() for part in y.split(each, -1))
        q, k, v = convolve(w, f"{name}.conv1d", torch.cat((q, k, v), -1)).split(
            [few * dim, few * dim, heads * width], -1
        )
        q, k = (unit(part.unflatten(-1, (few, dim)).float()).repeat_interleave(each, 1) for part in (q, k))
        v, learn = v.unflatten(-1, (heads, width)).float(), learn.sigmoid()
        forget = F.softplus(forget + w(f"{name}.dt_bias", heads).float())
        keep = (-w(f"{name}.A_log", heads).float().exp() * forget).exp()
        table, out = torch.zeros(heads, dim, width, device=x.device), []
        for i in range(len(x)):
            table, key = table * keep[i, :, None, None], k[i, :, :, None]
            table = table + learn[i, :, None, None] * key @ (v[i, :, None] - key.mT @ table)
            out.append((q[i, :, None] @ table)[:, 0] / math.sqrt(dim))
        y = norm(w, f"{name}.norm", torch.stack(out).to(x.dtype), s["linear_attn_o_norm_eps"])
        y = y.flatten(1) * gate.sigmoid() * s["linear_sigmoid_gate_scale"]
        return linear(w, f"{name}.out_proj", y, hidden)

    x = w("model.embed_tokens.weight", s["vocab_size"], hidden)[tokens]
    for index in range(s["num_hidden_layers"]):
        name = f"model.layers.{index}"
        mixer = latent if index in s["full_attention_layers"] else product
        y = mixer(f"{name}.self_attn", normed(f"{name}.input_layernorm", x))
        x = x + normed(f"{name}.post_self_attn_layernorm", y)
        y = feed_forward(index, f"{name}.mlp", normed(f"{name}.post_attention_layernorm", x))
        x = x + normed(f"{name}.post_feedforward_layernorm", y)
    x = normed("model.norm", x) @ w("lm_head.weight", s["vocab_size"], hidden).T
    most = s["final_logit_softcapping"]
    return (x.float() / most).tanh() * most


def xing4_0(s, w, tokens):
    hidden, eps, count = s["hidden_size"], s["rms_norm_eps"], s["hc_mult"]
    latent, feed_forward = deepseek(s, w, tokens.device, len(tokens))

    def through(name, x, part):
        """`x` has several streams, and each part says how to use them."""
        sizes = [count, count, count * count]
        rows = rms_norm(x.flatten(1), eps) @ w(f"{name}.hc_fn", sum(sizes), count * hidden).T
        factors, bias = w(f"{name}.hc_scale", 3).float(), w(f"{name}.hc_base", sum(sizes)).float()
        get, take, mix = (
            row * factor + more
            for row, factor, more in zip(rows.float().split(sizes, -1), factors, bias.split(sizes))
        )
        mix = mix.view(-1, count, count).clamp(s["mhc_h_res_clamp_min"], s["mhc_h_res_clamp_max"])
        mix = (mix - mix.amax(-1, keepdim=True)).exp()
        for _ in range(s["hc_sinkhorn_iters"]):
            mix = mix / (mix.sum(-1, keepdim=True) + s["hc_eps"])
            mix = mix / (mix.sum(-2, keepdim=True) + s["hc_eps"])
        y = part((get.sigmoid().to(x.dtype)[..., None] * x).sum(1))
        return (2 * take.sigmoid()).to(x.dtype)[..., None] * y[:, None] + mix.to(x.dtype) @ x

    x = w("model.embed_tokens.weight", s["vocab_size"], hidden)[tokens][:, None].repeat(1, count, 1)
    for index in range(s["num_hidden_layers"]):
        name = f"model.layers.{index}"

        def first(x):
            return latent(f"{name}.self_attn", norm(w, f"{name}.input_layernorm", x, eps))

        def second(x):
            return feed_forward(index, f"{name}.mlp", norm(w, f"{name}.post_attention_layernorm", x, eps))

        x = through(f"{name}.attn_hc", x, first)
        x = through(f"{name}.ffn_hc", x, second)
    x = norm(w, "model.norm", x.mean(1), eps)
    return x @ w("lm_head.weight", s["vocab_size"], hidden).T


# The names of DeepSeek V3, which several publishers use
def eka(s, w, tokens):
    """One part in each layer. The names are written as in DeepSeek V3, and then changed."""
    hidden, eps, device = s["hidden_size"], s["rms_norm_eps"], tokens.device
    names = {
        "self_attn.q_a_proj": "self_attention.linear_q_down_proj",
        "self_attn.q_a_layernorm": "self_attention.q_layernorm",
        "self_attn.q_b_proj": "self_attention.linear_q_up_proj",
        "self_attn.kv_a_proj_with_mqa": "self_attention.linear_kv_down_proj",
        "self_attn.kv_a_layernorm": "self_attention.kv_layernorm",
        "self_attn.kv_b_proj": "self_attention.linear_kv_up_proj",
        "self_attn.o_proj": "self_attention.linear_proj",
        "gate_proj": "linear_fc1.gate_proj",
        "up_proj": "linear_fc1.up_proj",
        "down_proj": "linear_fc2",
    }

    def renamed(name, *shape, exact=False):
        for old, new in names.items():
            name = name.replace(f".{old}.", f".{new}.")
        return w(name, *shape, exact=exact)

    latent, _ = deepseek(s, renamed, device, len(tokens))

    def experts(name, x):
        many, inner, few = s["n_routed_experts"], s["moe_intermediate_size"], s["moe_latent_size"]
        scores = (x.float() @ w(f"{name}.router.weight", many, hidden).float().T).sigmoid()
        better = w(f"{name}.router.e_score_correction_bias", many, exact=True).float()
        best = (scores + better).topk(s["num_experts_per_tok"]).indices
        shares = scores.gather(1, best)
        shares = shares / (shares.sum(-1, keepdim=True) + 1e-20) * s["routed_scaling_factor"]
        small = norm(w, f"{name}.fc1_latent_norm", linear(w, f"{name}.fc1_latent_proj", x, few), eps)
        y = torch.zeros(len(x), few, device=device)
        for i in range(many):
            row, place = (best == i).nonzero(as_tuple=True)
            one = gated(renamed, f"{name}.experts.{i}", small[row], inner)
            y.index_add_(0, row, one.float() * shares[row, place, None])
        y = norm(w, f"{name}.fc2_latent_norm", y.to(x.dtype), eps)
        shared = gated(renamed, f"{name}.shared_experts", x, inner * s["n_shared_experts"])
        return linear(w, f"{name}.fc2_latent_proj", y, hidden) + shared

    def mamba(name, x):
        heads, size = s["mamba_num_heads"], s["mamba_head_dim"]
        states, groups = s["mamba_state_dim"], s["mamba_num_groups"]
        inner, wide = heads * size, groups * states
        part = lambda part, size: x @ w(f"{name}.in_proj.weight.{part}", size, hidden).T
        gate, step = part("z", inner), part("dt", heads)

        def mixed(which, size):
            kernel = w(f"{name}.conv1d.weight.{which}", size, 1, 4)
            bias = w(f"{name}.conv1d.bias.{which}", size)
            y = F.pad(part(which, size).T[None], (3, 0))
            return F.silu(F.conv1d(y, kernel, bias, groups=size))[0].T.float()

        y = mixed("x", inner).unflatten(-1, (heads, size))
        each = lambda x: x.unflatten(-1, (groups, states)).repeat_interleave(heads // groups, 1)
        b, c = each(mixed("B", wide)), each(mixed("C", wide))
        step = F.softplus(step.float() + w(f"{name}.dt_bias", heads).float())
        keep = (-w(f"{name}.A_log", heads).float().exp() * step).exp()
        direct = w(f"{name}.D", heads).float()[:, None]
        state, out = torch.zeros(heads, size, states, device=device), []
        for i in range(len(x)):
            new = (step[i, :, None] * y[i])[..., None] * b[i, :, None]
            state = state * keep[i, :, None, None] + new
            out.append((state @ c[i, :, :, None])[..., 0] + direct * y[i])
        y = torch.stack(out).flatten(1).to(x.dtype) * F.silu(gate)
        return linear(w, f"{name}.out_proj", norm(w, f"{name}.norm", y, 1e-5, groups), hidden)

    shape = s["vocab_size"], hidden
    x = w("model.embedding.word_embeddings.weight", *shape)[tokens]
    for index, kind in enumerate(s["hybrid_override_pattern"]):
        name = f"model.decoder.layers.{index}"
        if kind == "M":
            weight = w(f"{name}.mixer.in_proj.layer_norm_weight", hidden)
            x = x + mamba(f"{name}.mixer", rms_norm(x, eps) * weight)
        elif kind == "E":
            x = x + experts(f"{name}.mlp", norm(w, f"{name}.pre_mlp_layernorm", x, eps))
        else:
            x = x + latent(f"{name}.self_attn", norm(w, f"{name}.input_layernorm", x, eps))
    return norm(w, "model.decoder.final_norm", x, eps) @ w("output_layer.weight", *shape).T


DEEPSEEK = {key: value for key, value in SIZES.items() if key != "head_dim"} | dict(
    num_key_value_heads=4,
    attention_bias=False,
    first_k_dense_replace=1,
    hidden_act="silu",
    kv_lora_rank=12,
    moe_intermediate_size=24,
    moe_layer_freq=1,
    n_group=1,
    n_routed_experts=4,
    n_shared_experts=1,
    norm_topk_prob=True,
    num_experts_per_tok=2,
    q_lora_rank=12,
    qk_nope_head_dim=8,
    qk_rope_head_dim=8,
    rope_scaling=dict(
        beta_fast=32,
        beta_slow=1,
        factor=4.0,
        mscale=1.0,
        mscale_all_dim=1.0,
        original_max_position_embeddings=32,
        type="yarn",
    ),
    rope_theta=10000.0,
    routed_scaling_factor=2.0,
    scoring_func="sigmoid",
    topk_group=1,
    topk_method="noaux_tc",
    v_head_dim=8,
)
# For both models of this family
RAON = dict(
    num_hidden_layers=3,
    q_lora_rank=12,
    kv_lora_rank=12,
    qk_nope_head_dim=8,
    qk_rope_head_dim=4,
    v_head_dim=8,
    mla_use_nope=True,
    mla_use_output_gate=True,
    raon_mhc_streams=4,
    rda_decay_rank=8,
    rda_config=dict(
        num_heads=2,
        head_dim=16,
        conv_kernel_size=4,
        full_rank_gate=True,
        gate_lower_bound=-5.0,
        mla_layers=[2],
        rda_layers=[1, 3],
    ),
)

# What computes the scores of each kind, and the settings of a tiny model
MODELS = {
    "dory2": (
        dory2,
        SIZES
        | dict(
            hidden_act="relu2",
            layer_types=["linear_attention", "mlp", "linear_attention", "full_attention", "mlp", "linear_attention"],
            linear_conv_kernel_dim=4,
            linear_key_head_dim=16,
            linear_num_householder=3,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_value_head_dim=8,
            loop_adapter_rank=8,
            loop_conditioning_hidden_size=8,
            loop_conditioning_max_loops=4,
            loop_input_mixing=True,
            n_input_layers=2,
            n_output_layers=1,
            n_recurrent_layers=3,
            n_recurrent_loops=2,
            num_hidden_layers=6,
        ),
    ),
    "nemotron_flash": (
        nemotron_flash,
        SIZES
        | dict(
            num_hidden_layers=7,
            layer_types=["deltanet", "f", "m2", "f", "a", "deltanet", "f"],
            head_dim=8,
            hidden_size=32,
            intermediate_size=0,
            ffn_expand_ratio=4,
            mamba2_headdim=16,
            mamba_d_conv=4,
            mamba_d_state=8,
            mamba_expand=2,
            num_memory_tokens=6,
            orig_max_position_embeddings=32,
            rope_theta=10000.0,
            rope_type="ntk",
            tie_word_embeddings=True,
        ),
    ),
    "phi4flash": (
        phi4flash,
        {name: value for name, value in SIZES.items() if name not in ("head_dim", "rms_norm_eps")}
        | dict(
            num_hidden_layers=8,
            num_attention_heads=8,
            num_key_value_heads=4,
            hidden_act="silu",
            layer_norm_eps=1e-5,
            mb_per_layer=2,
            sliding_window=8,
            tie_word_embeddings=True,
        ),
    ),
    "raon1_mini": (
        raon1,
        SIZES
        | RAON
        | dict(
            activation_situ_beta=4.0,
            activation_situ_linear_beta=25.0,
            first_k_dense_replace=1,
            hidden_act="situ",
            moe_intermediate_size=24,
            moe_layer_freq=1,
            moe_renormalize=True,
            moe_router_activation_func="sigmoid",
            num_experts=4,
            num_experts_per_token=2,
            num_shared_experts=1,
            reasoning_effort_steering=dict(alpha=dict(none=0, low=0.5, high=0.2), default="high", layers=[2]),
            routed_scaling_factor=1.0,
        ),
    ),
    "raon1_nano": (
        raon1,
        SIZES
        | RAON
        | dict(
            hidden_act="silu",
            tie_word_embeddings=True,
            per_layer_embedding_dim=8,
            per_layer_embedding_layout_version=2,
        ),
    ),
    "olala": (
        olala,
        dict(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=3,
            layers_config="MVM",
            num_attention_heads=8,
            num_signal_heads_diff=6,
            head_dim=16,
            max_position_embeddings=128,
            norm_epsilon=1e-6,
            tpa_rank=2,
            slw_wsize=16,
            softcap_attn=5.0,
            mamba_d_state=16,
            mamba_headdim=16,
            mamba_mimo_dim=2,
            moe_num_routed_experts=8,
            moe_num_active_experts=2,
            moe_routed_input_dim=16,
            moe_routed_intermediate_size=24,
            moe_routed_scaling_factor=2.5,
            moe_shared_intermediate_size=32,
            tie_word_embeddings=False,
        ),
    ),
    "PanguProMoE": (
        pangu_pro,
        {key: value for key, value in SIZES.items() if key != "head_dim"}
        | dict(
            hidden_act="silu",
            mlp_only_layers=[0],
            moe_intermediate_size=32,
            norm_topk_prob=True,
            num_experts=6,
            num_experts_per_tok=3,
            num_hidden_layers=3,
            num_mtp_layers=1,
            param_sink_number=6,
            param_sink_with_value=True,
            qk_nope_dim=16,
            qk_rope_dim=8,
            rope_theta=10000,
            routed_scaling_factor=2.5,
            router_enable_expert_bias=True,
            sandwich_norm=True,
            shared_expert_intermediate_size=48,
            tie_word_embeddings=False,
            v_channels=12,
        ),
    ),
    "PanguEmbedded": (pangu, SIZES | dict(bias=True, rope_theta=10000.0, tie_word_embeddings=True)),
    "Motif": (
        motif,
        SIZES
        | dict(
            hidden_act="poly_norm",
            attn_rms_norm_eps=1e-5,
            k_ratio=1,
            num_attention_heads=6,
            num_key_value_heads=4,
            num_noise_heads=2,
            rope_theta=10000.0,
        ),
    ),
    "aion_instruct": (with_norms, SIZES | WINDOWS | dict(hidden_act="silu")),
    "bailing_moe_linear": (
        ring,
        SIZES
        | dict(
            first_k_dense_replace=1,
            group_norm_size=4,
            hidden_act="silu",
            layer_group_size=2,
            linear_silu=False,
            moe_intermediate_size=32,
            moe_router_enable_expert_bias=True,
            moe_shared_expert_intermediate_size=32,
            n_group=4,
            norm_topk_prob=True,
            num_experts=12,
            num_experts_per_tok=3,
            num_hidden_layers=5,
            num_shared_experts=1,
            partial_rotary_factor=0.5,
            rope_theta=10000.0,
            routed_scaling_factor=2.5,
            score_function="sigmoid",
            topk_group=2,
            use_bias=False,
            use_qk_norm=True,
            use_qkv_bias=False,
        ),
    ),
    "k2_horizon": (
        k2_horizon,
        SIZES
        | dict(
            layernorm_num_groups=4,
            num_experts=0,
            query_key_norm=False,
            rope_head_dim=16,
            rope_theta=10000.0,
            rope_parameters=YARN | dict(attention_factor=1.2, beta_fast=128.0, beta_slow=4.0),
        ),
    ),
    "kanana2_tiny": (with_norms, SIZES | WINDOWS | dict(hidden_act="silu")),
    "k2_horizon_experts": (
        k2_horizon,
        SIZES
        | dict(
            attention_gate_func="softplus",
            decoder_sparse_step=1,
            layernorm_num_groups=2,
            mlp_only_layers=[0],
            model_type="k2_horizon",
            moe_gate_bias=True,
            moe_intermediate_size=24,
            mova_num_experts=6,
            mova_num_experts_per_tok=2,
            norm_topk_prob=True,
            num_experts=5,
            num_experts_per_tok=3,
            num_hidden_layers=3,
            num_shared_experts=1,
            query_key_norm=False,
            rope_head_dim=16,
            rope_parameters=dict(rope_theta=10000.0, rope_type="default"),
            router_scaling_factor=2.5,
            router_score_func="sigmoid",
        ),
    ),
    "mimo": (mimo, SIZES | dict(attention_bias=True, rope_theta=10000.0)),
    "minicpm": (
        minicpm,
        MINICPM
        | dict(
            hidden_size=64,
            rope_scaling=dict(
                rope_type="longrope",
                long_factor=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5],
                short_factor=[1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7],
                original_max_position_embeddings=128,
            ),
        ),
    ),
    "minicpm_sala": (
        minicpm,
        MINICPM
        | dict(
            attn_use_output_gate=True,
            attn_use_rope=False,
            head_dim=16,
            hidden_size=32,
            lightning_head_dim=16,
            lightning_nh=4,
            lightning_nkv=4,
            lightning_scale="1/sqrt(d)",
            lightning_use_rope=True,
            mixer_types=["minicpm4", "lightning-attn", "lightning-attn"],
            num_hidden_layers=3,
            qk_norm=True,
            sparse_config=dict(dense_len=8192),
            use_output_gate=True,
            use_output_norm=True,
        ),
    ),
    "nanbeige": (
        nanbeige,
        SIZES | dict(kv_channels=16, num_loops=2, rope_theta=10000.0, skip_loop_final_norm=False),
    ),
    "olmicro": (
        olmicro,
        SIZES
        | dict(
            attention_bias=False,
            embed_scale=5.5,
            embedding_norm_eps=1e-6,
            layer_types=["linear_attention", "full_attention", "linear_attention"],
            linear_allow_neg_eigval=True,
            linear_conv_kernel_dim=4,
            linear_key_head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_value_head_dim=8,
            num_hidden_layers=3,
            rope_parameters=dict(rope_theta=None),
            use_attention_gate=True,
            use_head_qk_norm=True,
        ),
    ),
    "plamo2": (
        plamo,
        {name: value for name, value in SIZES.items() if name != "head_dim"}
        | dict(
            attention_window_size=8,
            full_attention_idx=[1],
            hidden_size_per_head=16,
            mamba_d_conv=4,
            mamba_d_state=8,
            mamba_enabled=True,
            mamba_num_heads=3,
            mamba_step=2,
            num_hidden_layers=4,
            rope_local_theta=100.0,
            rope_theta=10000.0,
            tie_word_embeddings=True,
        ),
    ),
    "plamo3": (
        plamo,
        SIZES
        | dict(
            linear_type="normal",
            num_hidden_layers=3,
            rope_local_theta=100,
            rope_theta=10000,
            sliding_window=8,
            sliding_window_pattern=2,
            tie_word_embeddings=True,
            window_size=8,
        ),
    ),
    "sage_ncp": (
        sage_ncp,
        {name: value for name, value in SIZES.items() if name not in ("head_dim", "num_hidden_layers")}
        | dict(
            attention_output_gate=False,
            branch_output_rmsnorm=True,
            chunk_size=4,
            codebook_size=8,
            concept_merge_mode="raw_logits",
            concept_route_epsilon=1e-5,
            cross_mudd_block_size=4,
            cross_mudd_epsilon=1e-6,
            decoder_layers=4,
            encoder_cross_num_sources=2,
            encoder_layers=4,
            head_dim=16,
            kv_lora_rank=16,
            layernorm_epsilon=1e-6,
            linear_conv_kernel_dim=4,
            linear_key_head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_value_head_dim=8,
            mla_rotary_percent=1.0,
            mudd_epsilon=1e-6,
            num_codebooks=4,
            num_hidden_layers=16,
            num_key_value_heads=4,
            predictor_cross_num_sources=3,
            predictor_layers=8,
            q_lora_rank=24,
            qk_head_dim=8,
            qk_pos_emb_head_dim=8,
            rms_norm_eps=1e-6,
            rope_parameters=YARN | dict(attention_factor=1.0 + 0.1 * math.log(4.0), rope_theta=10000.0),
            rotary_base=10000.0,
            self_mudd_block_size=4,
            v_head_dim=16,
        ),
    ),
    "spark2_5": (
        spark,
        SIZES
        | WINDOWS
        | dict(
            attention_bias=False,
            gate_attn_act_mode="sigmoid",
            headwise_attn_output_gate=True,
            hidden_act="gelu",
            mlp_bias=False,
            rope_parameters={
                "full_attention": dict(partial_rotary_factor=0.25, rope_theta=10000),
                "sliding_attention": dict(partial_rotary_factor=1.0, rope_theta=100),
            },
        ),
    ),
    "eka_v1": (
        eka,
        DEEPSEEK
        | dict(
            enable_mamba=True,
            hybrid_override_pattern="MEM*ME",
            is_hybrid_model=True,
            mamba_head_dim=8,
            mamba_num_groups=2,
            mamba_num_heads=4,
            mamba_state_dim=16,
            moe_latent_size=16,
            moe_layer_freq=[0, 1, 0, 0, 0, 1],
            multi_latent_attention=True,
            num_hidden_layers=6,
            value_residual_subtraction=False,
        ),
    ),
    "gigachat4": (
        gigachat4,
        DEEPSEEK
        | dict(
            num_hidden_layers=3,
            final_logit_softcapping=30.0,
            full_attention_layers=[1],
            gated_attention=True,
            index_topk=128,
            layernorm_gating_weight=2.0,
            layernorm_type="pre_post",
            linear_attention_type="GigaChat4GatedDeltaNet",
            linear_attn_o_norm_eps=1e-6,
            linear_conv_kernel_dim=4,
            linear_gating_type="gated_rmsnorm_sigmoid",
            linear_key_head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_sigmoid_gate_scale=2.0,
            linear_use_short_conv=True,
            linear_value_head_dim=8,
            norm_type="GatedNorm",
            num_krope_heads=1,
            swiglu_limit=1.0,
            use_mla_scaling_factor=True,
            use_shared_expert_sigmoid=False,
        ),
    ),
    "sarvam_moe": (
        sarvam_moe,
        SIZES
        | dict(
            first_k_dense_replace=1,
            hidden_act="silu",
            moe_intermediate_size=24,
            moe_router_enable_expert_bias=True,
            moe_shared_expert_intermediate_size=24,
            n_group=1,
            norm_topk_prob=True,
            num_experts=4,
            num_experts_per_tok=2,
            num_shared_experts=1,
            rope_scaling=None,
            rope_theta=10000.0,
            routed_scaling_factor=2.5,
            score_function="sigmoid",
            topk_group=1,
            use_bias=False,
            use_qk_norm=True,
            use_qkv_bias=False,
            use_rmsnorm=True,
        ),
    ),
    "alice_ai": (
        alice_ai,
        {name: size for name, size in SIZES.items() if name != "intermediate_size"}
        | dict(
            block_attn_res_block_size=2,
            hidden_act="silu",
            kda_allow_negative_eigenvalues=False,
            layer_types=["linear_attention"] * 2 + ["full_attention", "linear_attention"],
            linear_conv_kernel_dim=4,
            linear_key_head_dim=8,
            linear_num_key_heads=4,
            linear_num_value_heads=4,
            linear_value_head_dim=8,
            moe_intermediate_size=32,
            mtp_num_hidden_layers=1,
            num_experts=6,
            num_experts_per_tok=3,
            num_hidden_layers=4,
            number_of_conv_states=3,
            output_router_logits=False,
            partial_rotary_factor=0.25,
            rope_theta=10000.0,
            router_bias_correction=True,
            router_score_function="sigmoid",
            shared_expert_intermediate_size=48,
            tie_word_embeddings=False,
        ),
    ),
    "trillion": (
        trillion,
        SIZES
        | dict(
            num_hidden_layers=3,
            attention_bias=False,
            attn_scale=1.0,
            attn_temperature_tuning=True,
            floor_scale=3.0,
            global_attention_freq=2,
            hidden_act="silu",
            mlp_bias=False,
            pretraining_tp=1,
            rope_scaling=None,
            rope_theta=10000.0,
            tie_word_embeddings=False,
        ),
    ),
    "xing4_0": (
        xing4_0,
        DEEPSEEK
        | dict(
            hc_eps=1e-6,
            hc_mult=4,
            hc_sinkhorn_iters=5,
            mhc_h_res_clamp_max=30,
            mhc_h_res_clamp_min=-30,
        ),
    ),
}


def complete(s):
    """Fills in what a publisher's code does without a setting."""
    s = dict(s)
    if "model_type" not in s:
        s["model_type"] = s["architectures"][0].removesuffix("ForCausalLM").lower()
    s.setdefault("head_dim", s.get("hidden_size_per_head"))
    s["head_dim"] = s["head_dim"] or s["hidden_size"] // s["num_attention_heads"]
    if s["model_type"].startswith("raon1_"):
        s.setdefault("rda_decay_rank", 128)
    return s


def tiny(*names):
    for name in names or MODELS:
        score, settings = MODELS[name]
        folder = Path(__file__).parent / "data" / name
        folder.mkdir(exist_ok=True)
        torch.manual_seed(0)
        settings = {"model_type": name} | settings
        weights, tokens = Random(), torch.randint(0, SIZES["vocab_size"], (40,))
        tokens = torch.cat((start_tokens(settings), tokens))
        with torch.inference_mode():
            scores = score(complete(settings), weights, tokens)
        (folder / "config.json").write_text(json.dumps(settings, indent=2, sort_keys=True) + "\n")
        made = {key: weight.contiguous().clone() for key, weight in weights.made.items()}
        save_file(made, folder / "model.safetensors", {"format": "pt"})
        save_file({"tokens": tokens.int(), "scores": scores.contiguous()}, folder / "expected.data")


# Parts that only guess several tokens at once
UNUSED = ("mtp.", "model.mtp_layers.", "model.concept_vq_pred_norm.")
UNUSED_PARTS = (".self_attn.indexer.",)
# Those of inputs are for rounding these, which does not happen here.
UNUSED_ENDS = (".prosres_scalar", ".input_scale")


def real(folder, text, out, device="cuda"):
    """`text` can also be a list of tokens as JSON."""
    is_list = text.endswith(".json")
    tokens = json.loads(Path(text).read_text()) if is_list else read_tokens(folder, text)
    settings = complete(json.loads(Path(folder, "config.json").read_text()))
    tokens = torch.cat((start_tokens(settings), torch.tensor(tokens))).to(device)
    found = {"tokens": tokens.int().cpu()}
    for kind in "float32", "bfloat16":
        weights = Weights(folder, getattr(torch, kind), device)
        with torch.inference_mode():
            scores = MODELS[settings["model_type"]][0](settings, weights, tokens)
        # openPangu: its file has one, but its settings say that it uses the embedding.
        unused = UNUSED + (("lm_head.",) if settings.get("tie_word_embeddings") else ())
        if settings.get("num_nextn_predict_layers") or settings.get("num_mtp_layers"):
            unused += (f"model.layers.{settings['num_hidden_layers']}.",)
        left = [name for name in weights.left if not name.startswith(unused) and not name.endswith(UNUSED_ENDS)]
        left = [name for name in left if not any(part in name for part in UNUSED_PARTS)]
        assert not left, sorted(left)[:20]
        found[kind] = scores.float().cpu().contiguous()
    save_file(found, out)


if __name__ == "__main__":
    ways = {"tiny": tiny, "real": real}
    ways[sys.argv[1]](*sys.argv[2:])
