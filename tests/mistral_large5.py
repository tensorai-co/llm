"""Writes the scores of NemoChonk, for the tests to compare with.

    python tests/mistral_large5.py tiny                # tests/data
    python tests/mistral_large5.py real FOLDER TEXT OUT  # the published model

Transformers does not have this model, and Mistral's own program only runs on the newest GPUs.
This follows the formulas of that program in plain PyTorch, without rounding anything to 8 bits.
Needs torch and safetensors, and mistral-common for a text. TEXT can also be a list of tokens
as JSON.
"""

import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

TINY = {
    "dim": 64,
    "n_layers": 11,
    "head_dim": 16,
    "hidden_dim": 96,
    "n_heads": 4,
    "n_kv_heads": 1,
    "rope_theta": 10000.0,
    "norm_eps": 1e-05,
    "vocab_size": 64,
    "tied_embeddings": False,
    "max_position_embeddings": 4096,
    "nope": "nope",
    "yarn": None,
    "ssmax_scaling": False,
    "lerope": False,
    "dsa": {
        "topk": 8,
        "n_heads": 8,  # with fewer, many tokens would have the score 0
        "head_dim": 8,
        "rope_head_dim": 0,
        "match_nope": True,
        "ssmax_scaling": False,
        "norm_eps": 1e-06,
        "sharing": "off,off,off,full,off,off,off,full,off,off,off",
        "fp8_indexer": True,
        "fp8_kv_cache": True,
    },
    "moe": {
        "expert_parallel": 1,
        "expert_model_parallel": 1,
        "route_every_n": 1,
        "first_k_dense_replace": 0,
        "num_experts": 6,
        "num_experts_per_tok": 2,
        "num_expert_groups": 1,
        "num_expert_groups_per_tok": 1,
        "routed_scale": 3.16,
        "expert_hidden_dim": 64,
        "num_shared_experts": 1,
        "expert_latent_dim": 32,
        "expert_latent_rms_norm": True,
        "shortcut_moe_pos1": True,
        "experts_fake_quant": "mxfp4",
        "renorm_strategy": "NORMALIZED_SIGMOID",
        "use_load_balancing_bias": True,
        "router_bias_space": "score",
    },
    "vision_encoder": {"image_token_id": 10},
    "mtp": {"n_layers": 1},
    "hybrid_layer_pattern": "M-M*EME*EM-",
    "layer_naming_convention": "megatron",
    "ffn_type": "squared_relu",
    "squared_relu_tanh_clamp_scale": 4.0,
    "unemb_logits_in_fp32": True,
    "gdp": {
        "n_qk_heads": 2,
        "n_v_heads": 2,
        "qk_head_dim": 16,
        "v_head_dim": 8,
        "conv_kernel_size": 4,
        "output_gate": "mamba2",
        "decay": {"activation": "softplus", "lower_bound": None},
        "num_householder": 3,
    },
    "residual": {
        "residual_discount": None,
        "wide_residual": {
            "num_residuals": 3,
            "wide_embedding": False,
            "write_init_scale": 0.01,
            "retention": {"init": 0.999, "max_forget": 0.1},
        },
    },
    "quantization": {"qscheme_act": "BLOCK"},
    "converted": {"PackMxfp4RoutedExperts": True},
}


def four_bits(codes, scales):
    """Floats with one bit for the sign, two for the exponent and one more. 32 share a scale."""
    table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=codes.device)
    table = torch.cat([table, -table])
    halves = torch.stack([codes & 15, codes >> 4], -1).flatten(-2)
    scales = torch.exp2(scales.float() - 127).repeat_interleave(32, -1)
    return table[halves.long()] * scales


def rms(x, weight, eps):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight


class Model:
    """Reads each weight when it is needed."""

    def __init__(self, folder, device="cpu", dtype=torch.float32):
        self.device, self.dtype = device, dtype
        self.config = json.loads(Path(folder, "params.json").read_text())
        self.places = {}
        for path in sorted(Path(folder).glob("consolidated*.safetensors")):
            file = safe_open(path, "pt")
            self.places |= {name: file for name in file.keys()}

    def raw(self, name):
        return self.places[name].get_tensor(name).to(self.device)

    def get(self, name):
        return self.raw(name).float()

    def linear(self, name, x):
        """Only this rounds in other types."""
        return (x.to(self.dtype) @ self.raw(f"{name}.weight").to(self.dtype).T).float()

    def read(self, logit, norm, streams):
        shares = self.get(logit).sigmoid()
        x = (streams * shares[:, None]).sum(1)
        return rms(x, self.get(f"{norm}.weight"), self.config["norm_eps"])

    def write(self, name, streams, y):
        most = self.config["residual"]["wide_residual"]["retention"]["max_forget"]
        keep = 1 - most * torch.sigmoid(-self.get(f"{name}.discount.retention_logit"))
        take = 2 * self.get(f"{name}.write_logit").sigmoid()
        return streams * keep[:, None] + y[:, None] * take[:, None]

    def between(self, x):
        limit = self.config["squared_relu_tanh_clamp_scale"]
        return (limit * torch.tanh(x / limit)).relu().square()

    def delta(self, name, x):
        sizes = self.config["gdp"]
        heads, steps = sizes["n_qk_heads"], sizes["num_householder"]
        length = len(x)
        mixed = []
        for part in "qkv":
            y = self.linear(f"{name}.w{part}", x).T[None]
            weight = self.get(f"{name}.{part}_conv1d.weight")[:, None]
            y = torch.nn.functional.pad(y, (weight.shape[-1] - 1, 0))
            y = torch.nn.functional.conv1d(y, weight, groups=len(weight))[0].T
            mixed.append(torch.nn.functional.silu(y))
        q, k, v = mixed
        unit = torch.nn.functional.normalize
        q = unit(q.view(length, heads, -1), dim=-1)
        k = unit(k.view(length, heads, steps, -1), dim=-1)
        v = v.view(length, heads, steps, -1)
        speed = self.linear(f"{name}.w_decay", x) + self.get(f"{name}.decay.dt_bias")
        speed = torch.nn.functional.softplus(speed) * self.get(f"{name}.decay.A_log").exp()
        keep = torch.exp(-speed)
        rate = self.linear(f"{name}.w_beta", x).sigmoid().view(length, heads, steps)
        table = torch.zeros(heads, k.shape[-1], v.shape[-1], device=x.device)
        found = []
        for token in range(length):
            table = table * keep[token, :, None, None]
            for step in range(steps):
                key = k[token, :, step]
                old = torch.einsum("hk,hkv->hv", key, table)
                change = (v[token, :, step] - old) * rate[token, :, step, None]
                table = table + torch.einsum("hk,hv->hkv", key, change)
            found.append(torch.einsum("hk,hkv->hv", q[token], table))
        y = torch.stack(found) / k.shape[-1] ** 0.5
        weight = self.get(f"{name}.o_norm.weight").view(heads, -1)
        gate = torch.nn.functional.silu(self.linear(f"{name}.wo_gate", x)).view(y.shape)
        y = rms(y * gate, weight, self.config["norm_eps"]).flatten(1)
        return self.linear(f"{name}.wo", y)

    def chosen(self, name, x):
        """Which tokens each one sees, as `[length, length]`"""
        sizes = self.config["dsa"]
        heads, length = sizes["n_heads"], len(x)

        def norm(part, x):
            part = f"{name}.{part}"
            weight, bias = self.get(f"{part}.weight"), self.get(f"{part}.bias")
            return torch.nn.functional.layer_norm(x, weight.shape, weight, bias, sizes["norm_eps"])

        q = self.linear(f"{name}.wq_b", norm("q_input_norm", x)).view(length, heads, -1)
        k = norm("k_norm", self.linear(f"{name}.wk", x))
        products = torch.einsum("qhd,kd->qhk", q, k).relu()
        ranked = torch.einsum("qhk,qh->qk", products, self.linear(f"{name}.weights_proj", x))
        sees = torch.ones(length, length, dtype=torch.bool, device=x.device).tril()
        ranked = ranked.masked_fill(~sees, -torch.inf)
        best = ranked.topk(min(sizes["topk"], length)).indices
        return torch.zeros_like(sees).scatter_(1, best, True) & sees

    def attention(self, name, x):
        heads, size = self.config["n_heads"], self.config["head_dim"]
        length = len(x)
        q = self.linear(f"{name}.wq", x).view(length, heads, size)
        k, v = self.linear(f"{name}.wk", x), self.linear(f"{name}.wv", x)
        scores = torch.einsum("qhd,kd->hqk", q, k) * size**-0.5
        scores = scores.masked_fill(~self.chosen(f"{name}.indexer", x), -torch.inf)
        y = torch.einsum("hqk,kd->qhd", scores.softmax(-1), v)
        return self.linear(f"{name}.wo", y.flatten(1))

    def two_layers(self, name, x):
        return self.linear(f"{name}.w2", self.between(self.linear(f"{name}.w1", x)))

    def experts(self, name, x):
        sizes = self.config["moe"]
        scores = self.linear(f"{name}.gate", x).sigmoid()
        ranked = scores + self.get(f"{name}.router_biases")
        best = ranked.topk(sizes["num_experts_per_tok"]).indices
        shares = scores.gather(1, best)
        shares = shares / shares.sum(1, keepdim=True) * sizes["routed_scale"]
        x = self.linear(f"{name}.routed_expert_down_proj", x)
        y = torch.zeros_like(x)
        for expert in best.unique().tolist():
            rows, places = torch.where(best == expert)
            part = f"{name}.experts.{expert}"
            read = lambda w: four_bits(self.raw(f"{part}.{w}.weight"), self.raw(f"{part}.{w}.weight_scale"))
            found = self.between(x[rows] @ read("w1").T) @ read("w2").T
            y.index_add_(0, rows, found * shares[rows, places, None])
        y = rms(y, self.get(f"{name}.routed_expert_norm.weight"), self.config["norm_eps"])
        return self.linear(f"{name}.routed_expert_up_proj", y)

    @torch.inference_mode()
    def scores(self, tokens):
        x = self.get("tok_embeddings.weight")[tokens.to(self.device).long()]
        count = self.config["residual"]["wide_residual"]["num_residuals"]
        streams = x[:, None].repeat(1, count, 1)
        pattern = self.config["hybrid_layer_pattern"]
        for index, kind in enumerate(pattern):
            name = f"layers.{index}"
            if kind in "-E":
                # Experts have the number of the part before them.
                after = name if kind == "-" else f"layers.{index - 1}"
                connection = f"{after}.ffn_connection"
                x = self.read(f"{connection}.reader.read_logit", f"{after}.ffn_norm", streams)
                if kind == "E":
                    reader = f"{after}.shortcut_moe_reader.read_logit"
                    early = self.read(reader, f"{after}.shortcut_moe_pre_norm", before)
                    y = self.experts(after, early) + self.two_layers(f"{after}.shared_experts", x)
                else:
                    y = self.two_layers(f"{after}.ffn.ffn", x)
                streams = self.write(f"{connection}.writer", streams, y)
                continue
            before = streams
            connection = f"{name}.attention_connection"
            x = self.read(f"{connection}.reader.read_logit", f"{name}.attention_norm", streams)
            mixer = self.delta if kind == "M" else self.attention
            streams = self.write(f"{connection}.writer", streams, mixer(f"{name}.attention", x))
        x = self.read("wide_residual_readout.read_logit", "norm", streams)
        return self.linear("output", x).cpu()


def shapes(config):
    """All weights for text, by their names"""
    hidden, moe, gdp, dsa = config["dim"], config["moe"], config["gdp"], config["dsa"]
    count = config["residual"]["wide_residual"]["num_residuals"]
    tokens = [config["vocab_size"], hidden]
    found = {"tok_embeddings.weight": tokens, "output.weight": tokens, "norm.weight": [hidden]}
    found["wide_residual_readout.read_logit"] = [count]
    heads, steps = gdp["n_qk_heads"], gdp["num_householder"]
    keys, values = heads * gdp["qk_head_dim"], heads * gdp["v_head_dim"]
    for index, kind in enumerate(config["hybrid_layer_pattern"]):
        name = f"layers.{index - (kind == 'E')}"
        part = "attention" if kind in "M*" else "ffn"
        for end in "reader.read_logit", "writer.write_logit", "writer.discount.retention_logit":
            found[f"{name}.{part}_connection.{end}"] = [count]
        found[f"{name}.{part}_norm.weight"] = [hidden]
        mixer = f"{name}.attention"
        if kind == "M":
            sizes = {"q": keys, "k": steps * keys, "v": steps * values}
            for part, size in sizes.items():
                found[f"{mixer}.w{part}.weight"] = [size, hidden]
                found[f"{mixer}.{part}_conv1d.weight"] = [size, gdp["conv_kernel_size"]]
            found |= {
                f"{mixer}.wo_gate.weight": [values, hidden],
                f"{mixer}.w_decay.weight": [heads, hidden],
                f"{mixer}.w_beta.weight": [heads * steps, hidden],
                f"{mixer}.wo.weight": [hidden, values],
                f"{mixer}.o_norm.weight": [values],
                f"{mixer}.decay.A_log": [heads],
                f"{mixer}.decay.dt_bias": [heads],
            }
        elif kind == "*":
            all_heads, size = config["n_heads"] * config["head_dim"], dsa["head_dim"]
            found |= {
                f"{mixer}.wq.weight": [all_heads, hidden],
                f"{mixer}.wk.weight": [config["head_dim"], hidden],
                f"{mixer}.wv.weight": [config["head_dim"], hidden],
                f"{mixer}.wo.weight": [hidden, all_heads],
                f"{mixer}.indexer.q_input_norm.weight": [hidden],
                f"{mixer}.indexer.q_input_norm.bias": [hidden],
                f"{mixer}.indexer.k_norm.weight": [size],
                f"{mixer}.indexer.k_norm.bias": [size],
                f"{mixer}.indexer.wq_b.weight": [dsa["n_heads"] * size, hidden],
                f"{mixer}.indexer.wk.weight": [size, hidden],
                f"{mixer}.indexer.weights_proj.weight": [dsa["n_heads"], hidden],
            }
        else:
            inner = config["hidden_dim"] if kind == "-" else moe["expert_hidden_dim"]
            plain = f"{name}.ffn.ffn" if kind == "-" else f"{name}.shared_experts"
            found |= {f"{plain}.w1.weight": [inner, hidden], f"{plain}.w2.weight": [hidden, inner]}
        if kind == "E":
            outer = moe["expert_latent_dim"]
            found |= {
                f"{name}.gate.weight": [moe["num_experts"], hidden],
                f"{name}.router_biases": [moe["num_experts"]],
                f"{name}.routed_expert_down_proj.weight": [outer, hidden],
                f"{name}.routed_expert_up_proj.weight": [hidden, outer],
                f"{name}.routed_expert_norm.weight": [outer],
                f"{name}.shortcut_moe_reader.read_logit": [count],
                f"{name}.shortcut_moe_pre_norm.weight": [hidden],
            }
    return found


def tiny():
    """Writes a small model with random weights, and the scores it gives."""
    folder = Path(__file__).parent / "data" / "mistral_large5"
    torch.manual_seed(0)
    folder.mkdir(exist_ok=True)
    (folder / "params.json").write_text(json.dumps(TINY, indent=2) + "\n")
    weights = {}
    for name, shape in shapes(TINY).items():
        weight = torch.empty(shape)
        if name.endswith("logit"):
            weight.normal_()
        elif len(shape) == 2:
            weight.normal_(std=0.3)
        else:
            weight.uniform_(0.5, 1.5)
        weights[name] = weight
        # These say how to round to 8 bits, which neither side does.
        if name.endswith((".ffn.w1.weight", "wq_b.weight")):
            weights[name.replace("weight", "qscale_weight")] = torch.ones(shape[0], shape[1] // 32)
    sizes = TINY["moe"]
    for index, kind in enumerate(TINY["hybrid_layer_pattern"]):
        for expert in range(sizes["num_experts"] if kind == "E" else 0):
            inner, outer = sizes["expert_hidden_dim"], sizes["expert_latent_dim"]
            for part, out, size in ("w1", inner, outer), ("w2", outer, inner):
                name = f"layers.{index - 1}.experts.{expert}.{part}.weight"
                weights[name] = torch.randint(0, 256, (out, size // 2), dtype=torch.uint8)
                scales = torch.randint(121, 125, (out, size // 32), dtype=torch.uint8)
                weights[name + "_scale"] = scales
    for name in "mtp_norm.weight", "vision_encoder.ln_pre.weight":
        weights[name] = torch.ones(3)
    save_file(weights, folder / "consolidated.safetensors", {"format": "pt"})
    tokens = torch.randint(0, TINY["vocab_size"], (40,))
    found = {"tokens": tokens.int(), "scores": Model(folder).scores(tokens).contiguous()}
    save_file(found, folder / "expected.data")


def real(folder, text, out, device="cuda"):
    if text.endswith(".json"):
        tokens = json.loads(Path(text).read_text())
    else:
        from mistral_common.tokens.tokenizers.tekken import Tekkenizer

        tokenizer = Tekkenizer.from_file(str(Path(folder, "tekken.json")))
        tokens = tokenizer.encode(Path(text).read_text(), bos=True, eos=False)
    tokens = torch.tensor(tokens)
    found = {"tokens": tokens.int()}
    for kind in "float32", "bfloat16":
        found[kind] = Model(folder, device, getattr(torch, kind)).scores(tokens).contiguous()
    save_file(found, out)


if __name__ == "__main__":
    ways = {"tiny": tiny, "real": real}
    ways[sys.argv[1]](*sys.argv[2:])
