"""Prints the entry of a model, from its page on Hugging Face.

    python docs/publishers/facts.py Qwen/Qwen3.5-9B

Needs only Python. Set HF_TOKEN for models with terms that you have accepted. Always set
`support` and shorten `name` by hand.
"""

import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

HUB = "https://huggingface.co"
FORMATS = "NVFP4 MXFP4 MXFP8 FP8 FP4 BF16 AWQ GPTQ GGUF INT4 INT8".split()


def get(path):
    request = urllib.request.Request(HUB + path)
    if token := os.environ.get("HF_TOKEN"):
        request.add_unredirected_header("Authorization", "Bearer " + token)
    with urllib.request.urlopen(request, timeout=60) as answer:
        return json.load(answer)


def config(page):
    try:
        return get(f"/{page}/resolve/main/config.json")
    except urllib.error.HTTPError as error:
        print(f"# no config.json: {error}", file=sys.stderr)
        return {}


def text_part(config):
    """The settings for text, if the model also reads pictures or sound"""
    names = ("text_config", "llm_config", "language_config")
    return next((config[name] for name in names if isinstance(config.get(name), dict)), config)


def first(config, *names):
    return next((config[name] for name in names if isinstance(config.get(name), int)), None)


def number(count):
    if count < 1e9:
        return f"{count / 1e6:.0f}M"
    return f"{float(f'{count / 1e9:.3g}'):.10g}B"


def weight_format(name, info):
    """The format of a page, by its name or by its weights"""
    for word in FORMATS:
        if re.search(rf"[-_.]{word}(?=$|[-_.])", name, re.IGNORECASE):
            return word
    types = info.get("safetensors", {}).get("parameters", {})
    method = info.get("config", {}).get("quantization_config", {}).get("quant_method", "")
    if method.upper() in FORMATS:
        return method.upper()
    return max(types, key=types.get, default=None)


def stem(page):
    words = "|".join(FORMATS)
    return re.sub(rf"[-_.]({words})(?=$|[-_.])", "", page, flags=re.IGNORECASE).lower()


def entry(page):
    parts = [("expand[]", part) for part in ("createdAt", "config", "safetensors", "gated")]
    info = get(f"/api/models/{page}?" + urllib.parse.urlencode(parts))
    account, name = page.split("/")
    copies = [("author", account), ("search", stem(name)), ("limit", 100), *parts]
    copies = get("/api/models?" + urllib.parse.urlencode(copies))
    pages = [(page, info)] + [(copy["id"], copy) for copy in copies if copy["id"] != page]
    formats = [weight_format(id, copy) for id, copy in pages if stem(id) == stem(page)]

    text = text_part(config(page))
    kind = text.get("model_type") or info.get("config", {}).get("model_type") or ""
    count = info.get("safetensors", {}).get("total")
    experts = first(
        text, "num_experts", "n_routed_experts", "num_local_experts", "moe_num_experts"
    )
    yield "name", name
    yield "page", page
    yield "added", info["createdAt"][:10]
    yield "type", kind.removesuffix("_text")
    yield "parameters", number(count) if count else None
    yield "context", first(text, "max_position_embeddings", "model_max_length", "max_seq_len")
    yield "experts", experts if experts != 1 else None
    yield "layers", sorted(set(text.get("layer_types") or []))
    yield "weights", list(dict.fromkeys(format for format in formats if format))
    yield "gated", "true" if info.get("gated") else None
    yield "support", "planned"


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1].count("/") != 1:
        sys.exit(__doc__)
    start = "  - "
    for key, value in entry(sys.argv[1]):
        if value:
            value = f"[{', '.join(value)}]" if isinstance(value, list) else value
            print(f"{start}{key}: {value}")
            start = "    "
