"""Writes the scores of models that Transformers does not have, for the tests to compare with.

    python tests/others.py tiny [MODEL..]          # tests/data
    python tests/others.py real FOLDER TEXT OUT    # a published model

The publishers of these models have their own code. Each function here does the same as that
code, but only for whole texts, and one layer at a time. Needs the same as `reference.py`.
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

    def __call__(self, name, *shape):
        weight = self.where[name].get_tensor(name)
        assert tuple(weight.shape) == shape, (name, weight.shape, shape)
        self.left.discard(name)
        return weight.to(self.device, self.dtype)


class Random:
    """Makes each weight when it is asked for."""

    def __init__(self):
        self.made = {}

    def __call__(self, name, *shape):
        if name not in self.made:
            # Larger than usual, so that every part changes the scores
            is_matrix = len(shape) >= 2
            weight = torch.randn(shape) * 0.3 if is_matrix else torch.rand(shape) + 0.5
            if "lambda_" in name:
                weight = weight * 0.2  # Many of them are multiplied and added.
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


def k2_horizon(s, w, tokens):
    return like_llama(s, w, tokens, groups=s["layernorm_num_groups"])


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

# What computes the scores of each kind, and the settings of a tiny model
MODELS = {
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
}


def complete(s):
    """Fills in what a publisher's code does without a setting."""
    s = dict(s)
    if "model_type" not in s:
        s["model_type"] = s["architectures"][0].removesuffix("ForCausalLM").lower()
    s.setdefault("head_dim", s.get("hidden_size_per_head"))
    s["head_dim"] = s["head_dim"] or s["hidden_size"] // s["num_attention_heads"]
    return s


def tiny(*names):
    for name in names or MODELS:
        score, settings = MODELS[name]
        folder = Path(__file__).parent / "data" / name
        folder.mkdir(exist_ok=True)
        torch.manual_seed(0)
        settings = {"model_type": name} | settings
        weights, tokens = Random(), torch.randint(0, SIZES["vocab_size"], (40,))
        with torch.inference_mode():
            scores = score(complete(settings), weights, tokens)
        (folder / "config.json").write_text(json.dumps(settings, indent=2, sort_keys=True) + "\n")
        made = {key: weight.contiguous().clone() for key, weight in weights.made.items()}
        save_file(made, folder / "model.safetensors", {"format": "pt"})
        save_file({"tokens": tokens.int(), "scores": scores.contiguous()}, folder / "expected.data")


# Parts that only guess several tokens at once
UNUSED = ("model.mtp_layers.",)


def real(folder, text, out, device="cuda"):
    """`text` can also be a list of tokens as JSON."""
    is_list = text.endswith(".json")
    tokens = json.loads(Path(text).read_text()) if is_list else read_tokens(folder, text)
    tokens = torch.tensor(tokens, device=device)
    settings = complete(json.loads(Path(folder, "config.json").read_text()))
    found = {"tokens": tokens.int().cpu()}
    for kind in "float32", "bfloat16":
        weights = Weights(folder, getattr(torch, kind), device)
        with torch.inference_mode():
            scores = MODELS[settings["model_type"]][0](settings, weights, tokens)
        # openPangu: its file has one, but its settings say that it uses the embedding.
        unused = UNUSED + (("lm_head.",) if settings.get("tie_word_embeddings") else ())
        left = [name for name in weights.left if not name.startswith(unused)]
        assert not left, sorted(left)[:20]
        found[kind] = scores.float().cpu().contiguous()
    save_file(found, out)


if __name__ == "__main__":
    ways = {"tiny": tiny, "real": real}
    ways[sys.argv[1]](*sys.argv[2:])
